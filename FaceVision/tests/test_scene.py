from types import SimpleNamespace
from pathlib import Path
import unittest
import json
import cv2
import numpy as np
from vision import SceneVision
from vision.reference import predict,ACTIONS
from vision.sources import read_image
from vision.sequence import Timeline,tags_for
from vision.adaptive import (REST,Calibration,personalize,exposure,pose,REFERENCE,IDS,
                             reject,intensities,obstruction)
from vision.dashboard import dashboard
from vision.trials import Trials
from main import records

IMAGE=Path(__file__).resolve().parents[1]/"examples"/"astronaut.png"


class Components(unittest.TestCase):
    def test_calibration(self):
        cal=Calibration()
        cal.begin()
        c=dict(REST,smile=.19,aspect=.01,eye_ratio=.98)
        for t in range(0,2500,100):
            cal.update(t,c,True)
        self.assertTrue(cal.active)
        cal.update(2500,None,False)
        self.assertEqual(cal.progress,0.)
        for t in range(2600,5700,100):
            cal.update(t,c,True)
        self.assertFalse(cal.active)
        self.assertAlmostEqual(cal.base["smile"],.19)
        self.assertLess(personalize(c,cal.base)["smile"],.19)
        cal.reset()
        self.assertIsNone(cal.base)

    def test_luminance(self):
        frame=np.tile(np.arange(256,dtype=np.uint8)[None,:,None],(50,1,3))
        self.assertIs(exposure(frame)[0],frame)
        dark=frame//4
        self.assertGreater(exposure(dark)[0].std(),dark.std())
        bright=frame//2+120
        self.assertGreater(exposure(bright)[0].std(),bright.std())

    def test_pose(self):
        for yaw in [-28.,0.,24.]:
            rv=np.array([0.,np.deg2rad(yaw),0.])
            K=np.array([[800.,0.,400.],[0.,800.,300.],[0.,0.,1.]])
            tv=np.array([0.,0.,800.])
            pts=cv2.projectPoints(REFERENCE,rv,tv,K,None)[0][:,0]
            raw=np.zeros((478,3))
            raw[IDS,:2]=pts/(800,600)
            raw[IDS,2]=(REFERENCE@cv2.Rodrigues(rv)[0].T)[:,2]/800
            from vision.core import FrameResult
            r=FrameResult(0,800,600,True,raw,raw,{},{},{},{},0.)
            angles,new=pose(r)
            self.assertAlmostEqual(angles["yaw"],yaw,delta=6.)
            self.assertEqual(angles["corrected"],bool(yaw))
            if yaw:
                self.assertFalse(np.array_equal(new.raw_landmarks,raw))

    def test_rejection(self):
        r=SimpleNamespace(detected=True,quality={"span":100},action_scores={"smile":.51,"wink":.49})
        a=dict(yaw=0.,pitch=0.,roll=0.)
        self.assertIn("confidence",reject(r,a,r.action_scores))
        self.assertEqual(predict(r),"uncertain")
        self.assertFalse(reject(r,a,{"neutral":.95,"wink":.05}))
        r.quality["occlusion_risk"]=True
        self.assertIn("occlusion",reject(r,a,{"neutral":.95,"wink":.05}))
        self.assertIn("pose",reject(r,dict(a,yaw=55),{"neutral":.95,"wink":.05}))

    def test_compound(self):
        c=dict(REST,smile=.87,ear_min=.05,blink_diff=.60,eye_ratio=.25)
        lv=intensities(c)
        self.assertEqual(tags_for("wink",lv),["wink","smile"])
        for a,b in [("open","frown"),("pout","wink"),("smile","open")]:
            lv=dict.fromkeys(ACTIONS,0.)
            lv[a]=lv[b]=.93
            self.assertEqual(tags_for(a,lv),[a,b])
        self.assertEqual(tags_for("uncertain",lv),[])

    def test_time_course(self):
        seq=Timeline()
        lv=dict.fromkeys(ACTIONS,0.)
        for t,val in [(0,.58),(100,.93),(200,.70)]:
            lv["smile"]=val
            _,ongoing,_=seq.step(t,"smile",lv)
        self.assertEqual(ongoing["smile"]["phase"],"falling")
        _,_,ended=seq.step(300,"uncertain",lv)
        self.assertEqual(ended[0]["duration_ms"],300)
        self.assertEqual(ended[0]["peak_ms"],100)
        self.assertAlmostEqual(ended[0]["peak"],.93)
        for t in range(400,13000,100):
            seq.step(t,"neutral",lv)
        self.assertLessEqual(seq.history[-1][0]-seq.history[0][0],10000)
        seq.step(15000,"smile",lv)
        self.assertEqual(len(seq.history),1)


class System(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img=read_image(IMAGE)

    def test_multiperson_video(self):
        crop=self.img[12:212,130:330]
        joined=np.hstack([crop,cv2.flip(crop,1)])
        with SceneVision(video=True,max_faces=3) as model:
            self.assertRaises(ValueError,model.calibrate)
            for t in (0,50,100):
                faces=model.process_all(joined,t)
                self.assertEqual(len(faces),2)
                self.assertEqual([r.quality["track_id"] for r in faces],[1,2])
                self.assertEqual(len(json.loads(records(faces,False))["faces"]),2)
                self.assertTrue(all(r.quality["tags"] for r in faces))
            self.assertIsNot(model.tracks[1].timeline,model.tracks[2].timeline)
            self.assertEqual(len(model.tracks[1].timeline.history),3)
            view=dashboard(joined,faces,model,selected=1)
            self.assertEqual(view.shape,(654,1270,3))

    def test_preview_modes(self):
        with SceneVision(video=True) as engine:
            faces=engine.process_all(self.img,0)
            r=faces[0]
            self.assertEqual(predict(r),"smile")
            self.assertEqual(len(r.quality["logit_delta"]),4)
            json.dumps(r.to_dict(raw=True),allow_nan=False)
            for mode in ("mesh","off","contour"):
                img=dashboard(self.img,faces,engine,mode=mode,prompt=Trials(".").step(0,r),mirror=True)
                self.assertEqual(img.shape,(654,1054,3))
            engine.calibrate()
            faces=engine.process_all(self.img,40)
            self.assertTrue(engine.cal.active)
            self.assertEqual(predict(faces[0]),"uncertain")
            self.assertEqual(dashboard(self.img,faces,engine).shape,(654,1054,3))
            faces=engine.process_all(np.zeros_like(self.img),80)
            self.assertEqual(predict(faces[0]),"no_face")
            self.assertFalse(faces[0].quality["tags"])
            self.assertEqual(engine.cal.progress,0.)
            self.assertEqual(len(engine.tracks[1].timeline.history),0)

    def test_reference(self):
        with SceneVision(video=False) as model:
            self.assertRaises(ValueError,model.set_reference,np.zeros_like(self.img))
            self.assertRaises(ValueError,model.set_reference,self.img)
            r=model.process(self.img)
            gray=cv2.cvtColor(self.img,cv2.COLOR_BGR2GRAY)
            pts=(r.raw_landmarks[:,:2]*512).astype(int)
            x,y=pts[13]
            gray[y-16:y+16,x-31:x+31]=0
            self.assertTrue(obstruction(gray,r))
