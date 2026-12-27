"""Local desktop UI using Python's bundled Tk toolkit, with bounded worker output."""
import argparse
import queue
from collections import deque
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import cv2
from PIL import Image, ImageTk
from .common import load_config, descriptions
from .pipeline import Pipeline
from .media import LatestCamera

BG, PANEL, TEXT, MUTED, ACCENT = "#0b1220", "#142034", "#edf4ff", "#91a5bf", "#63e6bd"


class App(tk.Tk):
    def __init__(self, config=None):
        super().__init__()
        self.title("SignSense · Traffic sign intelligence")
        self.geometry("1280x820"); self.minsize(950,650); self.configure(bg=BG)
        self.cfg=load_config(config); self.catalog=descriptions()
        self.pipeline=None; self.thread=None; self.stop_event=threading.Event()
        self.frames=queue.Queue(maxsize=1); self.events=queue.Queue()
        self.source=None; self.last_frame=None; self.last_raw=None; self.last_obs=[]; self.history_keys=set(); self.history_order=deque()
        self.photo=None; self.crop_photo=None
        style=ttk.Style(self); style.theme_use("clam")
        style.configure("TFrame",background=BG)
        style.configure("TLabel",background=BG,foreground=TEXT,font=("Segoe UI",11))
        style.configure("TButton",background=PANEL,foreground=TEXT,padding=9,font=("Segoe UI",10))
        style.map("TButton",background=[("active","#28425c")])
        style.configure("TCombobox",fieldbackground=PANEL,foreground=TEXT)
        header=tk.Frame(self,bg=BG); header.pack(fill="x",padx=24,pady=(20,10))
        tk.Label(header,text="SignSense",bg=BG,fg=ACCENT,font=("Segoe UI",28,"bold")).pack(side="left")
        tk.Label(header,text="LOCAL VISION  /  43 CLASSES",bg=BG,fg=MUTED,font=("Segoe UI",10)).pack(side="left",padx=20)
        self.language=tk.StringVar(value=self.cfg["language"])
        ttk.Combobox(header,textvariable=self.language,values=["fr","en"],width=5,state="readonly").pack(side="right")
        tools=tk.Frame(self,bg=BG); tools.pack(fill="x",padx=24,pady=6)
        self.selectors=[]
        for label,kind in [("Image","image"),("Vidéo","video")]:
            b=ttk.Button(tools,text=label,command=lambda k=kind:self.choose(k)); b.pack(side="left",padx=(0,8)); self.selectors.append(b)
        ttk.Label(tools,text="Caméra").pack(side="left",padx=5)
        self.camera=tk.IntVar(value=0)
        tk.Spinbox(tools,from_=0,to=9,width=3,textvariable=self.camera,bg=PANEL,fg=TEXT).pack(side="left")
        b=ttk.Button(tools,text="Webcam",command=self.choose_camera); b.pack(side="left",padx=8); self.selectors.append(b)
        self.start_button=ttk.Button(tools,text="▶ Démarrer",command=self.start); self.start_button.pack(side="left",padx=8)
        self.stop_button=ttk.Button(tools,text="■ Arrêter",command=self.stop,state="disabled"); self.stop_button.pack(side="left")
        ttk.Button(tools,text="Exporter l’image",command=self.export).pack(side="right")
        settings=tk.Frame(self,bg=BG); settings.pack(fill="x",padx=24,pady=4)
        self.det_conf=tk.DoubleVar(value=self.cfg["detector_threshold"])
        self.cls_conf=tk.DoubleVar(value=self.cfg["classifier_threshold"])
        for text,var in [("Seuil détection",self.det_conf),("Seuil classification",self.cls_conf)]:
            ttk.Label(settings,text=text).pack(side="left",padx=(0,6))
            tk.Spinbox(settings,from_=0,to=1,increment=.05,format="%.2f",textvariable=var,width=5,bg=PANEL,fg=TEXT).pack(side="left",padx=(0,20))
        ttk.Label(settings,text="Seuils appliqués au prochain démarrage",foreground=MUTED).pack(side="left")
        body=tk.Frame(self,bg=BG); body.pack(fill="both",expand=True,padx=24,pady=12)
        left=tk.Frame(body,bg=PANEL); left.pack(side="left",fill="both",expand=True)
        self.preview=tk.Label(left,text="Choisir une image, une vidéo ou la webcam\n\nLes prédictions nécessitent les deux modèles entraînés.",bg=PANEL,fg=MUTED,font=("Segoe UI",15))
        self.preview.pack(fill="both",expand=True)
        self.metrics=tk.Label(left,text="En attente · aucun résultat de reconnaissance",bg=PANEL,fg=ACCENT,font=("Consolas",11),anchor="w",padx=14,pady=12)
        self.metrics.pack(fill="x")
        side=tk.Frame(body,bg=BG,width=315); side.pack(side="right",fill="y",padx=(18,0)); side.pack_propagate(False)
        ttk.Label(side,text="PANNEAU RECONNU",foreground=MUTED).pack(anchor="w")
        self.crop=tk.Label(side,bg=PANEL,fg=MUTED,text="Aucun panneau",height=7); self.crop.pack(fill="x",pady=10)
        self.detail=tk.Label(side,text="La détection localise le panneau.\nLa classification attribue une classe.\nL’interprétation explique sa signification.",bg=BG,fg=TEXT,justify="left",wraplength=300,font=("Segoe UI",11))
        self.detail.pack(anchor="w",fill="x")
        ttk.Label(side,text="Panneaux dans cette image",foreground=MUTED).pack(anchor="w",pady=(14,4))
        self.signs=tk.Listbox(side,height=4,bg=PANEL,fg=TEXT,selectbackground="#28556c",borderwidth=0)
        self.signs.pack(fill="x"); self.signs.bind("<<ListboxSelect>>",self.select_sign)
        ttk.Label(side,text="HISTORIQUE DE SESSION",foreground=MUTED).pack(anchor="w",pady=(15,5))
        self.history=tk.Listbox(side,bg=PANEL,fg=TEXT,borderwidth=0,height=6); self.history.pack(fill="both",expand=True)
        self.status=tk.StringVar(value="Prêt · inférence locale · aucune API payante")
        tk.Label(self,textvariable=self.status,bg=BG,fg=MUTED,anchor="w",padx=24).pack(fill="x",pady=(0,5))
        tk.Label(self,text="Prototype universitaire · La confiance ne garantit pas le rejet des panneaux inconnus · Couverture allemande GTSRB",bg=BG,fg=MUTED,font=("Segoe UI",9)).pack(pady=(0,10))
        self.closing=False
        self.protocol("WM_DELETE_WINDOW",self.close)
        self.after(40,self.poll)

    def choose(self,kind):
        if self.thread and self.thread.is_alive(): return
        filters=[("Images","*.jpg *.jpeg *.png *.bmp *.ppm"),("Tous","*.*")] if kind=="image" else [("Vidéos","*.mp4 *.avi *.mov *.mkv"),("Tous","*.*")]
        path=filedialog.askopenfilename(filetypes=filters)
        if path:
            self.source=(kind,path); self.status.set(f"Sélection : {Path(path).name}")

    def choose_camera(self):
        if self.thread and self.thread.is_alive(): return
        try: index=self.camera.get()
        except tk.TclError: return
        self.source=("camera",index); self.status.set(f"Caméra {index} sélectionnée")

    def start(self):
        if self.thread and self.thread.is_alive(): return
        if self.source is None:
            self.status.set("Choisir une source avant de démarrer."); return
        try:
            cfg=self.cfg.copy(); cfg["detector_threshold"]=self.det_conf.get(); cfg["classifier_threshold"]=self.cls_conf.get()
            cfg["language"]=self.language.get()
            if not all(0<=cfg[k]<=1 for k in ("detector_threshold","classifier_threshold")):
                raise ValueError("Les seuils doivent être entre 0 et 1")
        except (ValueError,tk.TclError) as exc:
            self.status.set(str(exc)); return
        self.stop_event.clear(); self.history_keys.clear(); self.history_order.clear(); self.history.delete(0,"end")
        self.last_obs=[]; self.last_frame=None; self.last_raw=None; self.signs.delete(0,"end")
        self.preview.configure(image="",text="Chargement des modèles…")
        self.detail.configure(text="Chargement…"); self.crop.configure(image="",text="Aucun panneau")
        self.start_button.configure(state="disabled"); self.stop_button.configure(state="normal")
        for b in self.selectors: b.configure(state="disabled")
        self.status.set("Chargement et préparation…")
        self.thread=threading.Thread(target=self.work,args=(self.source,cfg),daemon=True); self.thread.start()

    def work(self,source,cfg):
        cap=None
        try:
            if self.pipeline is None: self.pipeline=Pipeline(cfg)
            self.pipeline.config=cfg; self.pipeline.reset()
            kind,value=source
            if kind=="image":
                image=cv2.imread(str(value))
                if image is None: raise RuntimeError("Image illisible")
                if not self.stop_event.is_set():
                    self.pipeline.process(image,track=False)
                    start=time.perf_counter(); rendered,obs,stats=self.pipeline.process(image,track=False)
                    stats["worker_ms"]=(time.perf_counter()-start)*1000
                    self.publish((rendered,image,obs,stats))
                return
            cap=LatestCamera(value) if kind=="camera" else cv2.VideoCapture(str(value))
            if kind!="camera" and not cap.isOpened(): raise RuntimeError("Vidéo illisible")
            fps=25 if kind=="camera" else cap.get(cv2.CAP_PROP_FPS)
            fps=fps if 1<=fps<=240 else 25
            sequence=-1; count=0
            while not self.stop_event.is_set():
                start=time.perf_counter()
                if kind=="camera": frame,sequence=cap.read(sequence,self.stop_event)
                else:
                    ok,frame=cap.read()
                    if not ok: break
                if frame is None: break
                if count==0: self.pipeline.process(frame,track=False)
                rendered,obs,stats=self.pipeline.process(frame)
                stats["worker_ms"]=(time.perf_counter()-start)*1000
                stats["warmup"]=count==0
                self.publish((rendered,frame,obs,stats)); count+=1
                if kind=="video": self.stop_event.wait(max(0,1/fps-(time.perf_counter()-start)))
            if not count and not self.stop_event.is_set(): raise RuntimeError("Aucune image lisible dans cette source")
        except Exception as exc:
            self.events.put(("error",str(exc)))
        finally:
            if cap is not None: cap.release()
            self.events.put(("done",None))

    def publish(self,item):
        try: self.frames.get_nowait()
        except queue.Empty: pass
        self.frames.put_nowait(item)

    def stop(self):
        self.stop_event.set(); self.status.set("Arrêt en cours…")

    def poll(self):
        try:
            rendered,raw,obs,stats=self.frames.get_nowait()
            self.last_frame,self.last_raw,self.last_obs=rendered,raw,obs
            image=Image.fromarray(cv2.cvtColor(rendered,cv2.COLOR_BGR2RGB))
            image.thumbnail((max(400,self.preview.winfo_width()-12),max(250,self.preview.winfo_height()-12)))
            self.photo=ImageTk.PhotoImage(image); self.preview.configure(image=self.photo,text="")
            latency=stats["worker_ms"]
            self.metrics.configure(text=f"{len(obs)} panneau(x) · {latency:.1f} ms · {1000/latency:.1f} FPS traitées" + (" · préchauffage" if stats.get("warmup") else ""))
            self.signs.delete(0,"end")
            lang=self.language.get()
            for o in obs:
                label=self.catalog[o["class_id"]][f"name_{lang}"] if o["accepted"] else "Incertain / Uncertain"
                self.signs.insert("end",f"#{o['track_id']} {label}")
                key=(o["track_id"],o["class_id"])
                if o["accepted"] and key not in self.history_keys:
                    self.history_keys.add(key); self.history_order.append(key)
                    if len(self.history_order)>500: self.history_keys.discard(self.history_order.popleft())
                    self.history.insert(0,time.strftime("%H:%M:%S")+"  "+label)
                    if self.history.size()>50: self.history.delete(50,"end")
            if obs: self.show_sign(0)
            else:
                self.crop.configure(image="",text="Aucun panneau détecté")
                self.detail.configure(text="Aucun panneau détecté dans cette image.")
        except queue.Empty: pass
        while True:
            try: kind,value=self.events.get_nowait()
            except queue.Empty: break
            if kind=="error":
                self.status.set("Erreur : "+value); self.detail.configure(text=value)
            else:
                self.start_button.configure(state="normal"); self.stop_button.configure(state="disabled")
                for b in self.selectors: b.configure(state="normal")
                if not self.status.get().startswith("Erreur"):
                    self.status.set("Traitement terminé · ressources libérées")
        if self.closing and not (self.thread and self.thread.is_alive()):
            self.destroy(); return
        self.after(40,self.poll)

    def select_sign(self,event=None):
        selected=self.signs.curselection()
        if selected: self.show_sign(selected[0])

    def show_sign(self,index):
        o=self.last_obs[index]; lang=self.language.get()
        x1,y1,x2,y2=o["box"]
        image=Image.fromarray(cv2.cvtColor(self.last_raw[y1:y2,x1:x2],cv2.COLOR_BGR2RGB))
        image.thumbnail((200,135)); self.crop_photo=ImageTk.PhotoImage(image)
        self.crop.configure(image=self.crop_photo,text="",height=145)
        if o["accepted"]:
            row=self.catalog[o["class_id"]]
            text=f"{row[f'name_{lang}']}\nClasse {o['class_id']} · {row['category']}\n\n{row[f'meaning_{lang}']}"
        else: text="Incertain / Uncertain\nConfiance ou marge insuffisante.\nAucune signification attribuée."
        text+=f"\n\nDétection : {o['detector_confidence']:.1%}\nClassification : {o['classifier_confidence']:.1%}\nScores non calibrés ; ce ne sont pas des garanties."
        self.detail.configure(text=text)

    def export(self):
        if self.last_frame is None:
            self.status.set("Aucune image traitée à exporter."); return
        path=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png")])
        if path:
            if cv2.imwrite(path,self.last_frame): self.status.set("Image annotée exportée.")
            else: self.status.set("Échec de l’export de l’image.")

    def close(self):
        self.closing=True; self.stop_event.set()
        self.status.set("Fermeture et libération des ressources…")
        if not (self.thread and self.thread.is_alive()): self.destroy()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--config"); p.add_argument("--smoke-test",action="store_true")
    args=p.parse_args(); app=App(args.config)
    if args.smoke_test: app.after(700,app.close)
    app.mainloop()


if __name__=="__main__": main()
