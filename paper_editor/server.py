"""Local click-to-edit PDF workspace for the TinyDoom manuscript."""
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit
from zipfile import ZipFile, ZIP_DEFLATED

from document import map_pages, passages

HERE = Path(__file__).resolve().parent
SUPPORT = Path.home() / 'Library/Application Support/TinyDoom Paper Editor'
TEXBIN = Path.home() / 'Library/TinyTeX/bin/universal-darwin'
PDF = 'TinyDoom CS230 draft.pdf'
ZIP = 'Overleaf source.zip'


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
        tmp = Path(f.name)
    os.replace(tmp, path)


class Conflict(ValueError):
    pass


class Paper:
    def __init__(self, root):
        self.root = root
        self.lock = threading.RLock()
        self.state = None
        self.cache = tempfile.TemporaryDirectory(prefix='tinydoom-paper-')
        self.build = Path(self.cache.name)
        if (root/ZIP).exists():
            with ZipFile(root/ZIP) as archive:
                self.names = archive.namelist()
        else:
            self.names = sorted(p.name for p in root.iterdir()
                                if p.suffix in {'.tex', '.bib', '.sty', '.png'})
        self.pdf_name = 'TinyDoom.pdf' if (root/'TinyDoom.pdf').exists() else PDF
        self.names = [n for n in self.names if Path(n).name == n]
        self.env = dict(os.environ)
        self.env['PATH'] = os.pathsep.join([str(TEXBIN), '/opt/homebrew/bin', self.env.get('PATH','')])
        self.env['TEXINPUTS'] = f".:{SUPPORT/'tex'}//:" + self.env.get('TEXINPUTS','')

    def inputs(self):
        return {name:(self.root/name).read_bytes() for name in self.names}

    def revision(self, inputs):
        return sha256(b''.join(sha256(blob).digest() for blob in inputs.values())).hexdigest()

    def run(self, cwd, args):
        result = subprocess.run(args, cwd=cwd, env=self.env, capture_output=True,
                                timeout=60, text=True, errors='replace')
        if result.returncode:
            log = result.stdout + result.stderr
            if '! ' in log:
                log = log[log.index('! '):]
            raise ValueError(log[-2200:].strip() or f'{args[0]} failed')

    def compile(self, inputs, previous):
        revision = self.revision(inputs)
        with tempfile.TemporaryDirectory(dir=self.build) as tmp:
            work = Path(tmp)
            for name, content in inputs.items():
                (work/name).write_bytes(content)
            latex = ['pdflatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','main.tex']
            self.run(work, latex)
            self.run(work, ['bibtex','main'])
            self.run(work, latex)
            self.run(work, latex)
            self.run(work, ['pdftotext','-bbox-layout','main.pdf','boxes.xml'])
            self.run(work, ['pdftoppm','-r','145','-png','main.pdf','page'])
            source = inputs['main.tex'].decode()
            blocks = passages(source)
            pages = map_pages((work/'boxes.xml').read_bytes(), blocks)
            word_count = sum(len(re.findall(r"\b[\w]+(?:[-’'][\w]+)*\b", ''.join(
                t['text'] for t in b['parts']))) for b in blocks if b['kind'] == 'prose')
            images = {int(p.stem.split('-')[-1]):p.read_bytes() for p in work.glob('page-*.png')}
            if len(pages) != len(images) or not pages:
                raise ValueError('Could not render every PDF page.')
            with ZipFile(work/'source.zip','w', ZIP_DEFLATED) as archive:
                for name, content in inputs.items():
                    archive.writestr(name, content)
            if self.inputs() != previous:
                raise Conflict('The paper changed during the render. Load the latest version and retry.')
            # Only a successful typeset can replace the shared draft. Source is committed last.
            pdf = (work/'main.pdf').read_bytes()
            atomic(self.root/self.pdf_name, pdf)
            atomic(self.root/ZIP, (work/'source.zip').read_bytes())
            if inputs['main.tex'] != previous['main.tex']:
                atomic(self.root/'main.tex', inputs['main.tex'])
            self.images = images
            self.state = dict(revision=revision, pages=pages, blocks=blocks,
                              source=source, words=word_count)
        return self.state

    def current(self):
        with self.lock:
            inputs = self.inputs()
            if self.state and self.revision(inputs) == self.state['revision']:
                return self.state
            return self.compile(inputs, inputs)

    def save(self, request):
        with self.lock:
            inputs = self.inputs()
            source = inputs['main.tex'].decode()
            if request.get('revision') != self.revision(inputs):
                raise Conflict('The shared paper changed. Copy your draft, then load the latest version.')
            if 'source' in request:
                new_source = request['source']
            else:
                blocks = passages(source)
                new_source = source
                for index, parts in sorted(request['edits'].items(), key=lambda item:int(item[0]), reverse=True):
                    block = blocks[int(index)]
                    editable = []
                    for part in parts:
                        if isinstance(part, int):
                            editable.append(block['parts'][part]['raw'])
                        else:
                            editable.append(escape_text(part))
                    new_source = new_source[:block['start']]+''.join(editable)+new_source[block['end']:]
            updated = dict(inputs)
            updated['main.tex'] = new_source.encode()
            return self.compile(updated, inputs)


ESCAPES = {'\\':r'\textbackslash{}','{':r'\{','}':r'\}', '$':r'\$', '&':r'\&',
           '#':r'\#', '%':r'\%', '_':r'\_', '^':r'\textasciicircum{}', '~':r'\textasciitilde{}'}


def escape_text(text):
    return ''.join(ESCAPES.get(c,c) for c in text)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, content, mime, status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(content)

    def data(self, value, status=200):
        self.reply(json.dumps(value).encode(),'application/json; charset=utf-8',status)

    def valid_host(self):
        return self.headers.get('Host') in {f'{host}:{self.server.server_port}' for host in ('127.0.0.1','localhost')}

    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        path = urlsplit(self.path).path
        paper = self.server.paper
        try:
            if path == '/api/paper':
                self.data({'paper':str(paper.root)})
            elif path == '/api/state':
                self.data(paper.current())
            elif path == '/api/revision':
                self.data({'revision':paper.revision(paper.inputs())})
            elif path == '/paper.pdf':
                self.reply((paper.root/paper.pdf_name).read_bytes(),'application/pdf')
            elif match := re.fullmatch(r'/pages/(\d+)\.png', path):
                with paper.lock:
                    if not paper.state:
                        paper.current()
                    self.reply(paper.images[int(match[1])],'image/png')
            elif path in ('/', '/editor.js', '/editor.css'):
                name, mime = {'/':('editor.html','text/html'), '/editor.js':('editor.js','text/javascript'),
                              '/editor.css':('editor.css','text/css')}[path]
                self.reply((HERE/name).read_bytes(),mime+'; charset=utf-8')
            else:
                self.send_error(404)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except Exception as exc:
            self.data({'error':str(exc)},422)

    def do_POST(self):
        if (not self.valid_host() or self.headers.get('Origin') != 'http://'+self.headers['Host']
                or self.headers.get_content_type() != 'application/json' or self.path != '/api/render'):
            return self.send_error(403)
        try:
            size = int(self.headers.get('Content-Length',0))
            if not 0 < size <= 2_000_000:
                return self.send_error(413)
            self.data(self.server.paper.save(json.loads(self.rfile.read(size))))
        except Conflict as exc:
            self.data({'error':str(exc)},409)
        except Exception as exc:
            self.data({'error':str(exc)},422)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper',type=Path,default=Path.home()/'Downloads/TinyDoom CS230 paper draft')
    parser.add_argument('--port',type=int,default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    server.paper = Paper(args.paper.resolve())
    server.serve_forever()
