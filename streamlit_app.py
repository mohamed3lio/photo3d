import base64
import os
import subprocess
import sys
import tempfile
import time

import streamlit as st
import streamlit.components.v1 as components

ROOT = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(ROOT, "photo3d.py")

st.set_page_config(page_title="صور ← موديل ثري دي", page_icon="🧊", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background: #0b1730; }
    h1, h2, h3, p, label, span, div { color: #eef !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("موديل ثري دي من صور")
st.write(
    "ارفع من ١٥ لـ ٤٠ صورة لنفس الجسم من زوايا مختلفة (لف حواليه بتداخل كبير بين الصور)، "
    "أو فيديو قصير بتلف بيه حواليه. السيرفر يبني الموديل وتشوفه هنا وتلف فيه."
)
st.caption(
    "المعالجة كلها حساب هندسي (فوتوجراميتري) من غير ذكاء اصطناعي. "
    "الصور بتترفع على السيرفر عشان المعالجة، وبتتمسح مع النتيجة بعد ما تقفل الصفحة."
)

with st.form("job"):
    photos = st.file_uploader(
        "الصور", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"], accept_multiple_files=True
    )
    video = st.file_uploader("أو فيديو قصير", type=["mp4", "mov", "avi", "mkv", "webm", "m4v"])
    frames = st.slider("عدد الإطارات من الفيديو", 12, 80, 40)
    fast = st.checkbox("سريع (دقة أقل)", value=False)
    go = st.form_submit_button("ابدأ")


def viewer_html(bin_bytes: bytes) -> str:
    b64 = base64.b64encode(bin_bytes).decode()
    return f"""
<div style="max-width:100%">
<canvas id="cv" style="width:100%;height:440px;background:#050a16;border-radius:10px;touch-action:none"></canvas>
<script>
(async()=>{{
const cv=document.getElementById('cv');const gl=cv.getContext('webgl');
const bin=atob("{b64}");
const u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);
const buf=u.buffer;const n=new Int32Array(buf,0,1)[0];
const xyz=new Float32Array(buf,4,n*3);const rgb=new Uint8Array(buf,4+n*12,n*3);
const vs=`attribute vec3 p;attribute vec3 c;uniform mat4 m;varying vec3 vc;void main(){{gl_Position=m*vec4(p,1.);gl_PointSize=2.5;vc=c;}}`;
const fs=`precision mediump float;varying vec3 vc;void main(){{gl_FragColor=vec4(vc,1.);}}`;
const sh=(t,s)=>{{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o}};
const pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pr);gl.useProgram(pr);
const bind=(a,d,sz,t,nm)=>{{const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,d,gl.STATIC_DRAW);const l=gl.getAttribLocation(pr,a);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,sz,t,nm,0,0)}};
bind('p',xyz,3,gl.FLOAT,false);bind('c',rgb,3,gl.UNSIGNED_BYTE,true);
const mu=gl.getUniformLocation(pr,'m');let ry=0.6,rx=-0.5,dist=3,drag=null;gl.enable(gl.DEPTH_TEST);
function draw(){{const w=cv.clientWidth,h=cv.clientHeight;if(cv.width!=w||cv.height!=h){{cv.width=w;cv.height=h}}gl.viewport(0,0,w,h);gl.clearColor(.02,.04,.09,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
const cy=Math.cos(ry),sy=Math.sin(ry),cx=Math.cos(rx),sx=Math.sin(rx),f=1/Math.tan(0.4),a=w/h,zn=.1,zf=20;
const R=[cy,sx*sy,-cx*sy,0, 0,cx,sx,0, sy,-sx*cy,cx*cy,0, 0,0,-dist,1];
const P=[f/a,0,0,0, 0,f,0,0, 0,0,(zf+zn)/(zn-zf),-1, 0,0,2*zf*zn/(zn-zf),0];
const M=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){{let s=0;for(let k=0;k<4;k++)s+=P[k*4+j]*R[i*4+k];M[i*4+j]=s}}
gl.uniformMatrix4fv(mu,false,M);gl.drawArrays(gl.POINTS,0,n)}}
const loop=()=>{{draw();requestAnimationFrame(loop)}};loop();
cv.onpointerdown=e=>{{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)}};cv.onpointerup=()=>drag=null;
cv.onpointermove=e=>{{if(!drag)return;ry+=(e.clientX-drag[0])*.01;rx+=(e.clientY-drag[1])*.01;rx=Math.max(-1.55,Math.min(1.55,rx));drag=[e.clientX,e.clientY]}};
cv.onwheel=e=>{{e.preventDefault();dist=Math.max(1.2,Math.min(10,dist*(e.deltaY>0?1.1:.9)))}};
}})();
</script>
<p style="font-size:.9em;opacity:.8">لف بالماوس أو بصباعك، وزوم بالعجلة أو بصباعين.</p>
</div>
"""


def run_pipeline(src, out, fast):
    cmd = [sys.executable, PIPELINE, src, "-o", out, "--frames", "40"]
    if fast:
        cmd += ["--size", "560", "--features", "1800", "--depth", "6"]
    else:
        cmd += ["--size", "640", "--features", "2200", "--depth", "6"]
    t0 = time.time()
    box = st.status("جاري المعالجة... (من دقيقتين لعشر دقايق)", expanded=True)
    log = box.empty()
    lines = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lines.append(line.rstrip())
        log.code("\n".join(lines[-12:]), language="text")
    p.wait()
    lines.append(f"exit code: {p.returncode}")
    log.code("\n".join(lines[-12:]), language="text")
    ok = p.returncode == 0 and os.path.exists(os.path.join(out, "viewer.bin"))
    box.update(label=("خلص" if ok else "حصلت مشكلة") + f" ({int(time.time() - t0)} ثانية)", state="complete" if ok else "error")
    return ok, lines


if go:
    work = tempfile.mkdtemp(prefix="photo3d_")
    src = None
    if photos:
        d = os.path.join(work, "in")
        os.makedirs(d)
        for i, f in enumerate(photos[:60]):
            ext = os.path.splitext(f.name)[1].lower() or ".jpg"
            with open(os.path.join(d, f"{i:04d}{ext}"), "wb") as fh:
                fh.write(f.getbuffer())
        src = d
        st.write(f"استلمت {len(photos)} صورة.")
    elif video is not None:
        ext = os.path.splitext(video.name)[1].lower() or ".mp4"
        src = os.path.join(work, "video" + ext)
        with open(src, "wb") as fh:
            fh.write(video.getbuffer())
        st.write("استلمت الفيديو.")
    else:
        st.warning("ارفع صور أو فيديو الأول.")
        st.stop()

    out = os.path.join(work, "out")
    ok, lines = run_pipeline(src, out, fast)
    if not ok:
        st.error(
            "المعالجة فشلت. غالبًا الصور مش متداخلة كفاية، أو الجسم لامع/سادة زيادة. "
            "جرب صور أكتر وأقرب لبعض، أو فعّل خيار «سريع»."
        )
        with st.expander("سجل التشغيل"):
            st.code("\n".join(lines[-80:]), language="text")
        st.stop()

    with open(os.path.join(out, "viewer.bin"), "rb") as fh:
        components.html(viewer_html(fh.read()), height=500, scrolling=False)

    prev = os.path.join(out, "preview.png")
    if os.path.exists(prev):
        st.image(prev, caption="ثلاث زوايا لنفس الموديل")

    cols = st.columns(3)
    for col, (name, label) in zip(cols, [("mesh.ply", "mesh.ply"), ("mesh.obj", "mesh.obj"), ("cloud.ply", "cloud.ply")]):
        path = os.path.join(out, name)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                col.download_button(label, fh.read(), file_name=name, key=name)

    st.caption("افتح ملفات mesh.ply / mesh.obj في MeshLab أو Blender (مجانيين).")
