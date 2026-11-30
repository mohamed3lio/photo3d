#!/usr/bin/env python3
"""صفحة ويب محلية: ارفع الصور من المتصفح واستلم الموديل. بتشتغل على جهازك بس (http://localhost:8000).
python web.py   (مفيش مكتبات زيادة غير اللي في requirements.txt)"""
import os, sys, uuid, subprocess, threading, json, html
from email.parser import BytesParser
from email.policy import default
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.join(ROOT, 'web_jobs')
state = {}  # job -> {'status':..., 'log':...}

PAGE = """<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>صور ← ثري دي</title><style>body{font-family:system-ui,Tahoma;background:#0b1730;color:#eef;max-width:720px;margin:2em auto;padding:0 1em}
.box{background:#14254a;border-radius:14px;padding:1.2em;margin:1em 0}button{background:#2f7cff;color:#fff;border:0;border-radius:10px;padding:.7em 1.4em;font-size:1em;cursor:pointer}
a{color:#7fb2ff}pre{background:#08101f;padding:1em;border-radius:10px;overflow:auto;direction:ltr;text-align:left;max-height:260px}img{max-width:100%;border-radius:10px}</style>
<h1>موديل ثري دي من صور</h1>%s"""

FORM = """<div class="box"><form method="post" action="/upload" enctype="multipart/form-data">
<p>اختار من ١٥ لـ ٤٠ صورة لنفس الجسم من زوايا مختلفة (لف حواليه، تداخل كبير بين الصور).</p>
<input type="file" name="photos" accept="image/*" multiple><br>
<p>أو بدل الصور: فيديو قصير (حوالي ٢٠ لـ ٦٠ ثانية) بتلف بيه حوالين الجسم بالراحة:</p>
<input type="file" name="video" accept="video/*"><br><br>
<label>عدد الإطارات من الفيديو: <input type="number" name="frames" value="40" min="12" max="80" style="width:4em"></label><br><br>
<label><input type="checkbox" name="fast" value="1"> سريع (دقة أقل)</label><br><br>
<button>ابدأ</button></form></div>
<p>كل المعالجة على جهازك. مفيش حاجة بتترفع لأي مكان.</p>"""


def run_job(job, fast, video=None, frames=40):
    d = os.path.join(JOBS, job)
    cmd = [sys.executable, os.path.join(ROOT, 'photo3d.py'), video or os.path.join(d, 'in'), '-o', os.path.join(d, 'out'), '--frames', str(frames)]
    if fast: cmd += ['--size', '800', '--features', '3000']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        state[job]['log'] += line
    p.wait()
    ok = p.returncode == 0 and os.path.exists(os.path.join(d, 'out', 'preview.png'))
    state[job]['status'] = 'done' if ok else 'error'


VIEWER = """<canvas id="cv" style="width:100%;height:420px;background:#050a16;border-radius:10px;touch-action:none"></canvas>
<script>
(async()=>{const cv=document.getElementById('cv');const gl=cv.getContext('webgl');
const buf=await (await fetch('BASEviewer.bin')).arrayBuffer();const n=new Int32Array(buf,0,1)[0];
const xyz=new Float32Array(buf,4,n*3);const rgb=new Uint8Array(buf,4+n*12,n*3);
const vs=`attribute vec3 p;attribute vec3 c;uniform mat4 m;varying vec3 vc;void main(){gl_Position=m*vec4(p,1.);gl_PointSize=2.5;vc=c;}`;
const fs=`precision mediump float;varying vec3 vc;void main(){gl_FragColor=vec4(vc,1.);}`;
const sh=(t,s)=>{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o};
const pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pr);gl.useProgram(pr);
const bind=(a,d,sz,t,nm)=>{const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,d,gl.STATIC_DRAW);const l=gl.getAttribLocation(pr,a);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,sz,t,nm,0,0)};
bind('p',xyz,3,gl.FLOAT,false);bind('c',rgb,3,gl.UNSIGNED_BYTE,true);
const mu=gl.getUniformLocation(pr,'m');let ry=0.6,rx=-0.5,dist=3,drag=null;gl.enable(gl.DEPTH_TEST);
function draw(){const w=cv.clientWidth,h=cv.clientHeight;if(cv.width!=w||cv.height!=h){cv.width=w;cv.height=h}gl.viewport(0,0,w,h);gl.clearColor(.02,.04,.09,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
const cy=Math.cos(ry),sy=Math.sin(ry),cx=Math.cos(rx),sx=Math.sin(rx),f=1/Math.tan(0.4),a=w/h,zn=.1,zf=20;
// model = Rx*Ry, then translate z=-dist, then perspective (column-major)
const R=[cy,sx*sy,-cx*sy,0, 0,cx,sx,0, sy,-sx*cy,cx*cy,0, 0,0,-dist,1];
const P=[f/a,0,0,0, 0,f,0,0, 0,0,(zf+zn)/(zn-zf),-1, 0,0,2*zf*zn/(zn-zf),0];
const M=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=P[k*4+j]*R[i*4+k];M[i*4+j]=s}
gl.uniformMatrix4fv(mu,false,M);gl.drawArrays(gl.POINTS,0,n)}
const loop=()=>{draw();requestAnimationFrame(loop)};loop();
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointerup=()=>drag=null;
cv.onpointermove=e=>{if(!drag)return;ry+=(e.clientX-drag[0])*.01;rx+=(e.clientY-drag[1])*.01;rx=Math.max(-1.55,Math.min(1.55,rx));drag=[e.clientX,e.clientY]};
cv.onwheel=e=>{e.preventDefault();dist=Math.max(1.2,Math.min(10,dist*(e.deltaY>0?1.1:.9)))};
})();
</script>"""


def PAGE_FMT(body):
    return PAGE.replace('%s', body)


class H(BaseHTTPRequestHandler):
    def send(self, body, ctype='text/html; charset=utf-8', code=200):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == '/': return self.send(PAGE.replace('%s', FORM))
        if self.path.startswith('/job/'):
            job = self.path.split('/')[2].split('?')[0]
            s = state.get(job)
            if not s: return self.send('مفيش شغل بالاسم ده', code=404)
            lg = '<pre>' + html.escape(s['log'][-3000:]) + '</pre>'
            if s['status'] == 'running':
                return self.send((PAGE_FMT('<div class="box">جاري المعالجة... (دقيقتين لعشر دقايق حسب عدد الصور)</div>' + lg)).replace('<title>', '<meta http-equiv="refresh" content="5"><title>'))
            if s['status'] == 'error':
                return self.send(PAGE_FMT('<div class="box">حصلت مشكلة. غالبًا الصور مش متداخلة كفاية. جرب صور أكتر وأقرب لبعض.</div>' + lg + '<a href="/">رجوع</a>'))
            base = f'/files/{job}/'; viewer = VIEWER.replace('BASE', base)
            return self.send(PAGE_FMT(f'<div class="box">{viewer}<p style="font-size:.9em">لف بالماوس أو بصباعك، وزوم بالعجلة أو بصباعين. (المعاين شغال أوفلاين بدون إنترنت)</p><img src="{base}preview.png"><p>حمّل: <a href="{base}mesh.ply">mesh.ply</a> | <a href="{base}mesh.obj">mesh.obj</a> | <a href="{base}cloud.ply">cloud.ply</a><br>افتحهم ببرنامج MeshLab أو Blender (مجانيين).</p></div><a href="/">شغل جديد</a>'))
        if self.path.startswith('/files/'):
            parts = self.path.split('/')
            if len(parts) == 4 and parts[3] in ('preview.png', 'mesh.ply', 'mesh.obj', 'cloud.ply', 'viewer.bin') and parts[2] in state:
                p = os.path.join(JOBS, parts[2], 'out', parts[3])
                if os.path.exists(p):
                    ct = 'image/png' if p.endswith('.png') else 'application/octet-stream'
                    return self.send(open(p, 'rb').read(), ct)
        self.send('مش موجود', code=404)

    def do_POST(self):
        if self.path != '/upload': return self.send('؟', code=404)
        n = int(self.headers.get('Content-Length', 0))
        msg = BytesParser(policy=default).parsebytes(
            b'Content-Type: ' + self.headers['Content-Type'].encode() + b'\r\n\r\n' + self.rfile.read(n))
        job = uuid.uuid4().hex[:8]; d = os.path.join(JOBS, job, 'in'); os.makedirs(d)
        fast = False; k = 0; video = None; frames = 40
        for part in msg.iter_parts():
            name = part.get_param('name', header='content-disposition')
            if name == 'fast': fast = True
            elif name == 'frames':
                try: frames = max(12, min(80, int(part.get_content().strip())))
                except Exception: pass
            elif name == 'video' and part.get_filename():
                ext = os.path.splitext(part.get_filename())[1].lower()
                if ext in ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'):
                    video = os.path.join(JOBS, job, 'video' + ext)
                    open(video, 'wb').write(part.get_payload(decode=True))
            elif name == 'photos' and part.get_filename():
                k += 1
                ext = os.path.splitext(part.get_filename())[1].lower()
                if ext in ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'):
                    open(os.path.join(d, f'{k:04d}{ext}'), 'wb').write(part.get_payload(decode=True))
        state[job] = {'status': 'running', 'log': ''}
        threading.Thread(target=run_job, args=(job, fast, video, frames), daemon=True).start()
        self.send_response(303); self.send_header('Location', f'/job/{job}'); self.end_headers()

    def log_message(self, *a): pass


if __name__ == '__main__':
    os.makedirs(JOBS, exist_ok=True)
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f'افتح المتصفح على http://localhost:{port}')
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
