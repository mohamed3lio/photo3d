import base64
import os
import subprocess
import sys
import tempfile
import time

import streamlit as st
import streamlit.components.v1 as components

import modelfile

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
    "ارفع فيديو قصير بتلف بيه حوالين الجسم، أو من ١٥ لـ ٤٠ صورة لنفس الجسم من زوايا مختلفة. "
    "السيرفر يبني الجسم نفسه بشكل مجسم، وتلفه وتشوفه من كل ناحية."
)
st.caption(
    "المعالجة كلها حساب هندسي (فوتوجراميتري) من غير ذكاء اصطناعي. "
    "الصور بتترفع على السيرفر عشان المعالجة، وبتتمسح مع النتيجة بعد ما تقفل الصفحة. "
    "كل ما الجسم يبقى لوحده في الكادر والخلفية هادية والتداخل بين الصور أكبر، الموديل يطلع أنضف."
)

VIEWER = """
<div style="max-width:100%">
<canvas id="cv" style="width:100%;height:460px;background:radial-gradient(circle at 50% 40%,#12224a,#050a16 70%);border-radius:12px;touch-action:none;cursor:grab"></canvas>
<script>
(async()=>{
const cv=document.getElementById('cv');
const gl=cv.getContext('webgl',{antialias:true,alpha:false,preserveDrawingBuffer:true});
if(!gl){document.body.innerHTML='<p style="color:#eef">المتصفح مش بيدعم WebGL</p>';return;}
const s=atob("__DATA__");const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);
const dv=new DataView(u.buffer);
const nv=dv.getInt32(4,true),nt=dv.getInt32(8,true);
let o=12;
const VP=new Float32Array(u.buffer,o,nv*3);o+=nv*12;
const VN=new Float32Array(u.buffer,o,nv*3);o+=nv*12;
const VC=new Uint8Array(u.buffer,o,nv*3);o+=nv*3;o+=(-(nv*3))%4;
const IDX=nt>0?new Int32Array(u.buffer,o,nt*3):null;
const vs=`attribute vec3 p;attribute vec3 n;attribute vec3 c;uniform mat4 m;uniform mat3 nm;uniform vec3 L;varying vec3 vc;
void main(){gl_Position=m*vec4(p,1.0);vec3 nn=normalize(nm*n);float d=abs(dot(nn,L));vc=c*(0.45+0.78*d);}`;
const fs=`precision mediump float;varying vec3 vc;void main(){gl_FragColor=vec4(vc,1.0);}`;
const sh=(t,src)=>{const o=gl.createShader(t);gl.shaderSource(o,src);gl.compileShader(o);return o};
const pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pr);gl.useProgram(pr);
const buf=(data,attr,size,type,norm)=>{const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
  const l=gl.getAttribLocation(pr,attr);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,size,type,!!norm,0,0);};
buf(VP,'p',3,gl.FLOAT,false);buf(VN,'n',3,gl.FLOAT,false);buf(VC,'c',3,gl.UNSIGNED_BYTE,true);
let IDX16=null,idxType=gl.UNSIGNED_SHORT;
if(IDX){let data=null;
  if(nv<65536){data=new Uint16Array(IDX);idxType=gl.UNSIGNED_SHORT;}
  else if(gl.getExtension('OES_element_index_uint')){data=IDX;idxType=gl.UNSIGNED_INT;}
  if(data){IDX16=data;const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,data,gl.STATIC_DRAW);}}
const mu=gl.getUniformLocation(pr,'m'),nu=gl.getUniformLocation(pr,'nm'),lu=gl.getUniformLocation(pr,'L');
gl.uniform3fv(lu,[0.42,0.55,0.72]);
gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);
let ry=0.6,rx=-0.35,dist=2.15,drag=null,lastUp=0;
function draw(t){
  const dpr=Math.min(window.devicePixelRatio||1,2);
  const w=Math.round(cv.clientWidth*dpr),h=Math.round(cv.clientHeight*dpr);
  if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}
  gl.viewport(0,0,w,h);gl.clearColor(0.02,0.04,0.09,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  if(!drag&&t-lastUp>1200){ry+=0.0045;}
  const cy=Math.cos(ry),sy=Math.sin(ry),cx=Math.cos(rx),sx=Math.sin(rx);
  const f=1/Math.tan(0.4),a=w/h,zn=0.1,zf=20;
  const R=[cy,sx*sy,-cx*sy,0, 0,cx,sx,0, sy,-sx*cy,cx*cy,0, 0,0,-dist,1];
  const P=[f/a,0,0,0, 0,f,0,0, 0,0,(zf+zn)/(zn-zf),-1, 0,0,2*zf*zn/(zn-zf),0];
  const M=new Float32Array(16);
  for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s2=0;for(let k=0;k<4;k++)s2+=P[k*4+j]*R[i*4+k];M[i*4+j]=s2;}
  gl.uniformMatrix4fv(mu,false,M);
  gl.uniformMatrix3fv(nu,false,new Float32Array([R[0],R[1],R[2],R[4],R[5],R[6],R[8],R[9],R[10]]));
  if(IDX16){gl.drawElements(gl.TRIANGLES,IDX16.length,idxType,0);}
  else{gl.drawArrays(gl.POINTS,0,nv);}
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];lastUp=0;cv.setPointerCapture(e.pointerId);cv.style.cursor='grabbing';};
cv.onpointerup=()=>{drag=null;lastUp=performance.now();cv.style.cursor='grab';};
cv.onpointercancel=()=>{drag=null;lastUp=performance.now();};
cv.onpointermove=e=>{if(!drag)return;ry+=(e.clientX-drag[0])*0.01;rx+=(e.clientY-drag[1])*0.01;rx=Math.max(-1.55,Math.min(1.55,rx));drag=[e.clientX,e.clientY];};
cv.onwheel=e=>{e.preventDefault();dist=Math.max(1.05,Math.min(9,dist*(e.deltaY>0?1.1:0.9)));};
})();
</script>
<p style="font-size:.9em;opacity:.8">لف بالماوس أو بصباعك، وزوم بالعجلة. الموديل بيلف لوحده لو سبت.</p>
</div>
"""


def viewer_html(bin_bytes: bytes) -> str:
    return VIEWER.replace("__DATA__", base64.b64encode(bin_bytes).decode())



def run_pipeline(src, out, fast):
    cmd = [sys.executable, PIPELINE, src, "-o", out, "--frames", "40"]
    if fast:
        cmd += ["--size", "560", "--features", "1800", "--depth", "6"]
    else:
        cmd += ["--size", "640", "--features", "2200", "--depth", "7"]
    t0 = time.time()
    box = st.status("جاري بناء الموديل... (من دقيقتين لعشر دقايق)", expanded=True)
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


MODE_BUILD = "صور أو فيديو، والسيرفر يبني الموديل"
MODE_VIEW = "موديل جاهز عندي، أعرضه زي ما هو"

mode = st.radio("إيه اللي معاك؟", (MODE_BUILD, MODE_VIEW), horizontal=True)

if mode == MODE_VIEW:
    st.caption(
        "ارفع موديل عملته بره (KIRI أو Polycam أو غيرهم) بصيغة OBJ أو GLB أو GLTF أو PLY أو STL، "
        "وهنعرضه هنا وتلفه وتشوفه من كل ناحية. مفيش أي معالجة على السيرفر، الملف بيتعرض زي ما هو."
    )
    with st.form("model"):
        mfile = st.file_uploader("ملف الموديل", type=["obj", "glb", "gltf", "ply", "stl"])
        extras = st.file_uploader(
            "ملفات مساعدة لو موجودة (mtl أو تكستشر أو bin)",
            type=["mtl", "bin", "png", "jpg", "jpeg", "webp", "bmp", "tga"],
            accept_multiple_files=True,
        )
        show = st.form_submit_button("اعرض الموديل")

    if show:
        if mfile is None:
            st.warning("ارفع ملف الموديل الأول.")
        else:
            try:
                with st.spinner("بجهز الموديل للعرض..."):
                    extra = {f.name: f.getvalue() for f in (extras or [])}
                    V, C, F = modelfile.load_model(mfile.name, mfile.getvalue(), extra)
                    blob, nv, nt = modelfile.viewer_bytes(V, C, F)
                st.success(f"جاهز: {nv:,} رأس، {nt:,} مثلث من {mfile.name}")
                components.html(viewer_html(blob), height=520, scrolling=False)
                st.download_button("نزّل الملف تاني", mfile.getvalue(), file_name=mfile.name)
            except Exception as exc:
                st.error(f"مقدرتش أقرا الملف ده: {exc}")
                st.caption(
                    "لو الملف GLTF ومحتاج ملف .bin أو تكستشر جنبه، ارفعهم في الخانة التانية. "
                    "GLB و OBJ و PLY و STL بيتبعتوا لوحدهم عادة."
                )
    st.stop()


with st.form("job"):
    photos = st.file_uploader(
        "الصور", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"], accept_multiple_files=True
    )
    video = st.file_uploader("أو فيديو قصير", type=["mp4", "mov", "avi", "mkv", "webm", "m4v"])
    frames = st.slider("عدد الإطارات من الفيديو", 12, 80, 40)
    fast = st.checkbox("سريع (دقة أقل)", value=False)
    go = st.form_submit_button("ابدأ")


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
        components.html(viewer_html(fh.read()), height=520, scrolling=False)

    prev = os.path.join(out, "preview.png")
    if os.path.exists(prev):
        st.image(prev, caption="تلات زوايا لنفس الموديل")

    cols = st.columns(3)
    for col, (name, label) in zip(cols, [("mesh.ply", "mesh.ply"), ("mesh.obj", "mesh.obj"), ("cloud.ply", "cloud.ply")]):
        path = os.path.join(out, name)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                col.download_button(label, fh.read(), file_name=name, key=name)

    st.caption("افتح ملفات mesh.ply / mesh.obj في MeshLab أو Blender (مجانيين).")
