"""Behavioral regressions for persistence, event selection, and actual media."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import soundfile as sf

from clipiq.cache import StageCache, atomic_json, fingerprint
from clipiq.selection import SelectionConfig, merge_events, split_interval, deduplicate, propose
from clipiq.persistent import validate_transcript, validate_features, streamed_audio
from clipiq.candidates.activity import percentile_normalize, detect_activity_windows
from clipiq.candidates.audio_speech import detect_audio_peaks
from clipiq.media.production import render, probe, validate_interval, captions


class TestPersistence(unittest.TestCase):
    def test_cache_roundtrip_and_hits(self):
        with tempfile.TemporaryDirectory() as d:
            c = StageCache(Path(d))
            payload = {"array": np.array([1., 2.]), "table": pd.DataFrame({"id": [1], "score": [.2]})}
            c.get("features", {"model": "base"}, lambda: payload)
            out = c.get("features", {"model": "base"}, lambda: self.fail("cache not reused"))
            np.testing.assert_array_equal(out["array"], payload["array"])
            pd.testing.assert_frame_equal(out["table"], payload["table"])
            self.assertEqual(c.events[-1]["status"], "hit")

    def test_corruption_recomputes(self):
        with tempfile.TemporaryDirectory() as d:
            c = StageCache(Path(d)); c.get("features", {}, lambda: [1])
            file = next(Path(d).rglob("*.json")); file.write_text('{"partial":')
            self.assertEqual(c.get("features", {}, lambda: [2]), [2])
            self.assertEqual(c.events[-1]["status"], "corrupt_recomputed")

    def test_checksum_detects_valid_json_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            c = StageCache(Path(d)); c.get("features", {}, lambda: [1])
            file=next(Path(d).rglob("*.json")); data=json.loads(file.read_text());data["payload"]=[99];atomic_json(file,data)
            self.assertEqual(c.get("features", {}, lambda: [2]), [2])

    def test_parameter_and_force_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            c=StageCache(Path(d));c.get("t", {"model":"a"},lambda:1)
            self.assertEqual(c.get("t",{"model":"b"},lambda:2),2)
            self.assertEqual(StageCache(Path(d),True).get("t",{"model":"a"},lambda:3),3)

    def test_same_size_replacement_changes_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"v";p.write_bytes(b"old");a=fingerprint(p);p.write_bytes(b"new")
            self.assertNotEqual(a,fingerprint(p))

    def test_failed_compute_does_not_publish(self):
        with tempfile.TemporaryDirectory() as d:
            def fail(): raise RuntimeError("interrupted")
            with self.assertRaises(RuntimeError): StageCache(Path(d)).get("f",{},fail)
            self.assertEqual(list(Path(d).rglob("*.json")),[])

    def test_empty_dataframe_restores_columns(self):
        with tempfile.TemporaryDirectory() as d:
            c=StageCache(Path(d));c.get("f",{},lambda:pd.DataFrame(columns=["start","end"]))
            self.assertEqual(list(c.get("f",{},lambda:None).columns),["start","end"])

    def test_nonfinite_json_is_rejected_without_overwriting(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"v.json";atomic_json(p,{"value":1})
            with self.assertRaises(ValueError): atomic_json(p,{"value":float("nan")})
            self.assertEqual(json.loads(p.read_text()),{"value":1})

    def test_legacy_aggregate_is_not_a_timeline(self):
        with self.assertRaises(KeyError): validate_features({"average_energy":1},"rms",10)
        with self.assertRaises(ValueError): validate_features({"rms":[1],"times":[20]},"rms",10)

    def test_bad_transcript_rejected(self):
        for segment in [{"start":-1,"end":2,"text":"x"},{"start":1,"end":20,"text":"x"},
                        {"start":1,"end":float("nan"),"text":"x"}]:
            with self.assertRaises(ValueError):validate_transcript({"segments":[segment]},10)

    def test_streamed_rms_matches_centered_reference(self):
        with tempfile.TemporaryDirectory() as d:
            rng=np.random.default_rng(42);samples=rng.normal(0,.1,100003).astype("float32")
            p=Path(d)/"a.wav";sf.write(p,samples,16000,subtype="FLOAT")
            data=streamed_audio(p,len(samples)/16000)
            padded=np.pad(samples,(1024,1024))
            expected=np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(padded,2048)[::512]**2,axis=1))
            np.testing.assert_allclose(data["rms"],expected,rtol=1e-6)


class TestEventSelection(unittest.TestCase):
    def row(self, start, end, event="event-a", score=.8):
        return {"start":start,"end":end,"source_start":start,"source_end":end,
                "source_candidate_ids":[str(start)],"evidence":[event],"ranking_score":score,
                "score":score,"reason_codes":[]}

    def test_adjacent_shared_event_merges(self):
        rows=merge_events([self.row(1,5),self.row(5.5,10)],SelectionConfig())
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]["end"],10)

    def test_nearby_distinct_events_do_not_merge(self):
        self.assertEqual(len(merge_events([self.row(1,5,"a"),self.row(4,8,"b")],SelectionConfig())),2)

    def test_conflicting_speech_is_not_merged(self):
        a,b=self.row(1,5),self.row(2,6);a["speech"]="red car overtakes";b["speech"]="blue team hiding"
        self.assertEqual(len(merge_events([a,b],SelectionConfig())),2)

    def test_chain_is_bounded(self):
        rows=merge_events([self.row(i,i+8) for i in range(0,100,4)],SelectionConfig(max_duration=20))
        self.assertGreater(len(rows),1)
        self.assertTrue(all(r["end"]-r["start"]<=20 for r in rows))

    def test_nested_payoff_preserved(self):
        self.assertEqual(len(merge_events([self.row(0,40),self.row(10,15)],SelectionConfig())),2)

    def test_long_speech_splits_and_flags_uncertainty(self):
        parts=split_interval(0,95,[{"start":0,"end":95}],{},SelectionConfig(max_duration=30))
        self.assertTrue(all(b-a<=30 for a,b,_ in parts));self.assertEqual(parts[-1][1],95)
        self.assertTrue(any(flag for _,_,flag in parts))

    def test_split_prefers_observed_speech_end(self):
        parts=split_interval(0,80,[{"start":0,"end":28},{"start":29,"end":60}],{},SelectionConfig(max_duration=30))
        self.assertEqual(parts[0][1],28)

    def test_short_tail_is_balanced(self):
        parts=split_interval(0,8.2,[],{},SelectionConfig(max_duration=8))
        self.assertTrue(all(2<=b-a<=8 for a,b,_ in parts))

    def test_duplicate_needs_event_and_overlap(self):
        self.assertEqual(len(deduplicate([self.row(1,10,"a"),self.row(1.1,10.1,"b")])),2)
        out=deduplicate([self.row(1,10),self.row(1.1,10.1)])
        self.assertEqual(len(out),1);self.assertEqual(len(out[0]["source_candidate_ids"]),2)

    def test_empty_proposals(self):
        data={"video_duration":10,"transcription":{"segments":[]},"audio_events":[],
              "visual_features":{"times":[0,10],"visual_activity":[0,0]},
              "audio_speech":{"ranked":pd.DataFrame()},"multimodal_activity":{"ranked":pd.DataFrame()}}
        self.assertEqual(propose(data),[])

    def test_no_speech_and_adapter_failure(self):
        class Broken:
            def assess(self,**kwargs): raise RuntimeError("offline")
        data={"video_duration":10,"video_path":"v","transcription":{"segments":[]},"audio_events":[],
              "visual_features":{"times":[0,10],"visual_activity":[0,0]},
              "audio_speech":{"ranked":pd.DataFrame([{"candidate_id":0,"start":1,"end":5,"ranking_score":.8}])},
              "multimodal_activity":{"ranked":pd.DataFrame()}}
        out=propose(data,semantic_adapter=Broken())[0]
        self.assertTrue(out["review_required"]);self.assertIn("payoff_incomplete",out["reason_codes"])
        self.assertTrue(any("fallback" in n for n in out["review_notes"]))

    def test_nonfinite_configuration_rejected(self):
        for value in [float("nan"),float("inf"),0,-1]:
            with self.assertRaises(ValueError):SelectionConfig(max_duration=value)

    def test_constant_activity_does_not_invent_events(self):
        np.testing.assert_array_equal(percentile_normalize([0,0,0]),[0,0,0])
        self.assertEqual(detect_audio_peaks({"rms":np.zeros(3),"times":np.arange(3)}),[])
        self.assertEqual(detect_activity_windows({"combined_activity":np.zeros(3),"times":np.arange(3)}),[])

    def test_tied_activity_is_order_independent(self):
        result=percentile_normalize([1,3,1,3]);self.assertEqual(result[0],result[2]);self.assertEqual(result[1],result[3])

    def test_timestamp_validation(self):
        for args in [(-1,2,10),(1,11,10),(1,float("nan"),10),(2,1,10)]:
            with self.assertRaises(ValueError):validate_interval(*args)
        with self.assertRaises(ValueError):validate_interval(0,10,10,5)

    def test_caption_alignment_clamps_to_clip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.srt";captions([{"start":1,"end":4,"text":"Hi"}],2,3,p)
            self.assertIn("00:00:00,000 --> 00:00:01,000",p.read_text())
            with self.assertRaises(FileExistsError):captions([{"start":1,"end":4,"text":"Hi"}],2,3,p)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"FFmpeg required")
class TestIntegratedMedia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        sr=16000;t=np.arange(sr*8)/sr;y=.4*np.sin(2*np.pi*440*t)*((t>2)&(t<3.5))
        sf.write(cls.root/"a.wav",y,sr)
        cls.video=cls.root/"events.mp4"
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=160x96:rate=12:duration=8",
                        "-i",str(cls.root/"a.wav"),"-c:v","libx264","-threads","1","-c:a","aac",str(cls.video)],check=True,capture_output=True)
        cls.silent=cls.root/"silent.mp4"
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=black:size=160x96:rate=12:duration=3",
                        "-c:v","libx264","-threads","1",str(cls.silent)],check=True,capture_output=True)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_clean_process_cache_reuse_and_render_duration(self):
        output=self.root/"cli"
        cmd=[sys.executable,"-m","clipiq","run",str(self.video),"--output",str(output),"--no-speech","--top-k","2","--max-duration","4"]
        for _ in range(2):
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
        manifests=list((output/"runs").glob("*/manifest.json"));self.assertEqual(len(manifests),2)
        latest=json.loads(Path(json.loads((output/"latest.json").read_text())["manifest"]).read_text())
        self.assertTrue(all(x["status"]=="hit" for x in latest["cache"]))
        exports=[r for r in latest["clips"] if r.get("export")];self.assertTrue(exports)
        for r in exports:
            self.assertAlmostEqual(probe(Path(r["export"]["path"]))["duration"],r["end"]-r["start"],delta=.3)
            self.assertLessEqual(r["end"]-r["start"],4)

    def test_no_audio_static_video_produces_no_invented_clips(self):
        from clipiq.application import run
        result=run(self.silent,self.root/"silent-run")
        self.assertEqual(result["clips"],[]);self.assertEqual(result["status"],"complete")

    def test_corrupt_media_fails_with_manifest(self):
        from clipiq.application import run
        path=self.root/"broken.mp4";path.write_bytes(b"not a video")
        with self.assertRaises(ValueError):run(path,self.root/"broken-run",no_speech=True)
        m=json.loads(next((self.root/"broken-run"/"runs").glob("*/manifest.json")).read_text())
        self.assertEqual(m["status"],"failed")

    def test_render_no_clobber_and_portrait(self):
        p=self.root/"portrait.mp4";render(self.video,.5,2,p,portrait=True)
        self.assertEqual((probe(p)["width"],probe(p)["height"]),(360,640))
        with self.assertRaises(FileExistsError):render(self.video,.5,2,p)

    def test_missing_ffmpeg(self):
        with patch("clipiq.media.production.shutil.which",return_value=None):
            with self.assertRaisesRegex(RuntimeError,"FFmpeg"):render(self.video,0,1,self.root/"missing.mp4")

    def test_external_transcript_reused_without_whisper(self):
        from clipiq.persistent import analyze
        p=self.root/"transcript.json";atomic_json(p,{"segments":[{"start":1,"end":2,"text":"Look here."}]})
        with patch("clipiq.pipeline.transcribe_audio",side_effect=AssertionError("must reuse")):
            result=analyze(self.video,self.root/"external-cache",transcript=p)
        self.assertEqual(result["transcription"]["segments"][0]["text"],"Look here.")

    def test_review_http_range_approval_and_csrf(self):
        from clipiq.application import run
        from clipiq.review import make_server
        output=self.root/"review";manifest=run(self.video,output,no_speech=True,top_k=1)
        server=make_server(output,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        url=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url) as r:self.assertIn(b"ClipIQ",r.read())
            with urlopen(Request(url+"/media/source",headers={"Range":"bytes=0-31"})) as r:
                self.assertEqual(r.status,206);self.assertEqual(len(r.read()),32)
            with self.assertRaises(HTTPError) as denied:
                urlopen(Request(url+"/api/review",data=b"{}",method="POST"))
            self.assertEqual(denied.exception.code,403)
            c=manifest["clips"][0]
            payload=json.dumps({"run_id":manifest["run_id"],"clip_id":c["clip_id"],"action":"approve","start":1,"end":3}).encode()
            with urlopen(Request(url+"/api/review",data=payload,headers={"X-ClipIQ-Token":server.state.token})) as r:
                decision=json.load(r)
            self.assertEqual(decision["action"],"approve");self.assertTrue(Path(decision["export"]["path"]).exists())
            with urlopen(url+"/media/review/"+decision["decision_id"]) as r:self.assertGreater(len(r.read()),100)
        finally:
            server.shutdown();server.server_close();thread.join()

@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"FFmpeg required")
class TestCacheStageIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TestIntegratedMedia.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_missing_model_never_downloads_implicitly(self):
        from clipiq.persistent import analyze
        with patch.dict(os.environ,{"XDG_CACHE_HOME":str(self.root/"no-models")}), \
             patch("clipiq.pipeline.transcribe_audio",side_effect=AssertionError("unexpected model load")) as transcribe:
            with self.assertRaisesRegex(RuntimeError,"allow-model-download"):
                analyze(self.video,self.root/"model-check")
            transcribe.assert_not_called()

    def test_only_corrupted_stage_recomputed(self):
        from clipiq.persistent import analyze
        cache=self.root/"selective-cache"
        analyze(self.video,cache,no_speech=True)
        next((cache/"visual_features").glob("*.json")).write_text("interrupted")
        result=analyze(self.video,cache,no_speech=True)
        statuses={x["stage"]:x["status"] for x in result["cache_info"]}
        self.assertEqual(statuses["visual_features"],"corrupt_recomputed")
        self.assertEqual(statuses["audio_features"],"hit")
        self.assertEqual(statuses["transcription"],"hit")
        self.assertEqual(statuses["candidates"],"hit")

    def test_legacy_timelines_adopted_and_originals_preserved(self):
        from clipiq.persistent import analyze
        first=analyze(self.video,self.root/"legacy-first",no_speech=True)
        legacy=self.root/"legacy";legacy.mkdir()
        for key in ("audio_features","visual_features"):
            data={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in first[key].items()}
            (legacy/f"events_{key}.json").write_text(json.dumps(data))
        (legacy/"events_transcription.json").write_text('{"segments":[]}')
        before={p.name:p.read_bytes() for p in legacy.iterdir()}
        with patch("clipiq.persistent.streamed_audio",side_effect=AssertionError("must reuse audio")), \
             patch("clipiq.persistent.visual_features",side_effect=AssertionError("must reuse visuals")):
            result=analyze(self.video,self.root/"legacy-second",legacy_dir=legacy)
        self.assertEqual(before,{p.name:p.read_bytes() for p in legacy.iterdir()})
        self.assertTrue(any("unverified" in w for w in result["warnings"]))
