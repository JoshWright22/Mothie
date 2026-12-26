"""Mothie desktop. Local Ollama chat, using only the mothie model."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
HOST = 'http://127.0.0.1:11434'
BG, PANEL, LINE = '#171627', '#232139', '#423d5e'
TEXT, MUTED, MINT, PINK = '#fff6e6', '#bcb7d3', '#92e6cf', '#f5afbc'
FONT = 'Segoe UI'


def worker(folder):
    request = folder/'prompt'
    if not request.exists():
        return
    result = folder/'output'
    try:
        prompt = request.read_text(encoding='utf8')
        (folder/'started').write_text(datetime.datetime.now().strftime('%I:%M:%S %p'))
        data = dict(model='mothie', prompt=prompt, raw=True, stream=True, keep_alive=0,
                    options={'num_predict': min(160, 1024-len(prompt.encode()))})
        req = Request(HOST+'/api/generate', json.dumps(data).encode(),
                      {'Content-Type': 'application/json'})
        with urlopen(req, timeout=90) as response, result.open('w', encoding='utf8', newline='') as out:
            for line in response:
                if not request.exists():
                    return
                event = json.loads(line)
                if event.get('error'):
                    raise RuntimeError(event['error'])
                out.write(event.get('response', ''))
                out.flush()
                if event.get('done'):
                    return
        raise RuntimeError('Ollama stopped early.')
    except Exception as exc:
        if request.exists():
            message = exc.read().decode(errors='replace') if isinstance(exc, HTTPError) else str(exc)
            (folder/'error').write_text(message, encoding='utf8')


def mascot(parent):
    c = tk.Canvas(parent, width=144, height=90, bg=BG, highlightthickness=0)
    for sign in (-1, 1):
        def wing(coords, color):
            points = [(72+sign*x, y) for x, y in coords]
            c.create_polygon(points, smooth=True, fill=color, outline=BG, width=2)
        wing([(0,42),(64,30),(40,87),(16,77)], '#9f8bcf')
        wing([(0,44),(68,-2),(65,35),(46,67),(23,61)], MINT)
        wing([(36,22),(73,1),(62,47),(55,30)], '#57a9a6')
        x = 72+sign*32
        c.create_oval(x-6,33,x+6,45,fill='#ffe49a',outline='')
        c.create_line(72,38,72+sign*10,12,72+sign*21,8,smooth=True,fill=PINK,width=3)
        x = 72+sign*20
        c.create_oval(x-3,5,x+3,11,fill=PINK,outline='')
    c.create_oval(62,42,82,79,fill='#ffcb88',outline=BG,width=2)
    c.create_oval(52,24,92,57,fill='#ffedc6',outline=BG,width=2)
    for x in (64,80):
        c.create_oval(x-2,37,x+2,42,fill=BG,outline='')
    c.create_line(68,43,72,48,76,43,smooth=True,fill=BG,width=2)
    return c


class App:
    def __init__(self, root):
        self.root = root
        root.title('Mothie Chat  |  Ollama')
        root.geometry('790x690')
        root.minsize(610, 550)
        root.configure(bg=BG)
        self.task = None
        self.output = ''
        self.history = []
        self.pending = ''
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill='x', padx=28, pady=(22,14))
        self.label(bar, 'Mothie', 21, TEXT, True).pack(side='left')
        self.status = self.label(bar, 'Checking Ollama...', 10, MINT)
        self.status.pack(side='right')
        tk.Frame(root, bg=LINE, height=1).pack(fill='x', padx=28)
        footer = tk.Frame(root, bg=BG)
        footer.pack(side='bottom', fill='x', padx=28, pady=(12,22))
        self.count = self.label(footer, '', 10, MUTED)
        self.count.pack(side='left')
        self.button(footer, 'New chat', self.clear).pack(side='right', padx=(10,0))
        self.go = self.button(footer, 'Send  →', self.toggle, MINT, BG)
        self.go.pack(side='right')
        self.prompt = self.editor(5, TEXT)
        self.prompt.pack(side='bottom', fill='x', padx=28)
        self.label(root, 'Message     ·     Enter to send    /    Shift + Enter for a new line', 10, MUTED).pack(
            side='bottom', anchor='w', padx=28, pady=(14,7))
        self.prompt.bind('<<Modified>>', self.changed)
        self.prompt.bind('<Return>', self.enter)
        self.empty = tk.Frame(root, bg=BG)
        self.empty.pack(fill='both', expand=True)
        center = tk.Frame(self.empty, bg=BG)
        center.place(relx=.5, rely=.5, anchor='center')
        mascot(center).pack()
        self.label(center, 'Chat with Mothie', 21, TEXT, True).pack(pady=(6,3))
        self.label(center, 'A small experimental model running on your computer. Answers can be wrong.', 10, MUTED).pack()
        chips = tk.Frame(center, bg=BG)
        chips.pack(pady=18)
        for title, example in [('Say hello', 'Hello!'), ('Science', 'Why is the sky blue?'),
                               ('Python', 'What is a Python list?')]:
            self.button(chips, title, lambda s=example: self.fill(s)).pack(side='left', padx=5)
        self.results = tk.Frame(root, bg=BG)
        row = tk.Frame(self.results, bg=BG)
        row.pack(fill='x', padx=28, pady=10)
        self.note = self.label(row, '', 10, MINT)
        self.note.pack(side='left')
        self.button(row, 'Copy', self.copy).pack(side='right')
        self.answer = self.editor(6, TEXT, self.results)
        self.answer.pack(fill='both', expand=True, padx=28)
        self.answer.configure(state='disabled')
        self.changed()
        self.prompt.focus_set()
        root.protocol('WM_DELETE_WINDOW', self.close)
        threading.Thread(target=self.probe, daemon=True).start()

    def probe(self):
        try:
            with urlopen(HOST+'/api/tags', timeout=3) as r:
                names = [model['name'] for model in json.load(r)['models']]
            label = '●   Ollama    /    mothie:latest' if 'mothie:latest' in names else 'Install mothie in Ollama'
        except OSError:
            label = 'Start Ollama and retry'
        self.root.after(0, lambda: self.status.configure(text=label))

    def label(self, parent, text, size, color, bold=False):
        return tk.Label(parent, text=text, bg=BG, fg=color, font=(FONT,size,'bold' if bold else 'normal'))

    def button(self, parent, text, command, bg=PANEL, fg=TEXT):
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg, activebackground=PINK,
                         activeforeground=BG, relief='flat', bd=0, padx=16, pady=8, cursor='hand2',
                         font=(FONT,10,'bold'))

    def editor(self, rows, color, parent=None):
        return tk.Text(parent or self.root, wrap='word', height=rows, width=1, bg=PANEL, fg=color,
                       font=(FONT,12), insertbackground=MINT, selectbackground='#575084',
                       relief='flat', padx=14, pady=12, highlightthickness=1,
                       highlightbackground=LINE, highlightcolor=MINT, undo=parent is None)

    def changed(self, event=None):
        n = len(self.prompt.get('1.0','end-1c').encode())
        self.count.configure(text=f'{n} / 800 message bytes', fg=PINK if n>800 else MUTED)
        self.prompt.edit_modified(False)

    def fill(self, text):
        self.prompt.delete('1.0','end')
        self.prompt.insert('1.0', text)
        self.prompt.focus_set()

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.output)

    def enter(self, event):
        if event.state & 1:
            return None
        if not self.task:
            self.toggle()
        return 'break'

    def context(self):
        current = 'User: ' + self.pending + '\nMothie:'
        for q, a in reversed(self.history):
            previous = f'User: {q}\nMothie: {a}\n'
            if len((previous+current).encode()) > 864:
                break
            current = previous+current
        return current

    def show(self, text):
        self.output = text
        self.answer.configure(state='normal')
        self.answer.delete('1.0','end')
        self.answer.tag_configure('you', foreground=PINK, font=(FONT,10,'bold'), spacing3=4)
        self.answer.tag_configure('bot', foreground=MINT, font=(FONT,10,'bold'), spacing3=4)
        for q, a in self.history + [(self.pending, text.lstrip())]:
            self.answer.insert('end', 'You\n', 'you')
            self.answer.insert('end', q+'\n\n')
            self.answer.insert('end', 'Mothie\n', 'bot')
            self.answer.insert('end', a+'\n\n')
        self.answer.see('end')
        self.answer.configure(state='disabled')

    def stop(self):
        if self.task:
            (Path(self.task[0].name)/'prompt').unlink(missing_ok=True)
            self.note.configure(text='Stopped')
            self.task = None
            self.go.configure(text='Send  →', bg=MINT)

    def clear(self):
        self.stop()
        self.fill('')
        self.history.clear()
        self.pending = self.output = ''
        self.answer.configure(state='normal')
        self.answer.delete('1.0','end')
        self.answer.edit_reset()
        self.answer.configure(state='disabled')
        self.prompt.edit_reset()
        self.results.pack_forget()
        self.empty.pack(fill='both', expand=True)

    def close(self):
        self.stop()
        self.root.destroy()

    def toggle(self, event=None):
        if self.task:
            self.stop()
            return 'break'
        text = self.prompt.get('1.0','end-1c')
        if not text.strip() or len(text.encode()) > 800:
            self.root.bell()
            self.prompt.focus_set()
            return 'break'
        self.empty.pack_forget()
        self.results.pack(fill='both', expand=True)
        self.note.configure(text='Waiting for Firefighter...')
        self.pending = text.strip()
        self.fill('')
        self.show('')
        temp = tempfile.TemporaryDirectory(prefix='mothie-')
        folder = Path(temp.name)
        (folder/'prompt').write_bytes(self.context().encode())
        cmd = ['firefighter', 'run', '--gpu', '--spot', '--minutes','2','--ram','2','--vram','1',
               '--name','Mothie desktop','--',str(Path(sys.executable).with_name('python.exe')),
               str(Path(__file__).resolve()), '--worker', str(folder)]
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as error:
            self.note.configure(text='Could not start Firefighter')
            self.show(str(error))
            temp.cleanup()
            return 'break'
        self.task = (temp, proc)
        self.go.configure(text='Stop', bg=PINK)
        self.poll(self.task)
        return 'break'

    def poll(self, job):
        temp, proc = job
        folder = Path(temp.name)
        done = proc.poll() is not None
        if self.task is job:
            started = folder/'started'
            if started.exists():
                self.note.configure(text='Started '+started.read_text())
            output = folder/'output'
            if output.exists():
                self.show(output.read_bytes().decode(errors='replace'))
            if done:
                if (folder/'error').exists() or proc.returncode:
                    self.note.configure(text='Could not complete')
                    self.show((folder/'error').read_text(encoding='utf8') if (folder/'error').exists()
                              else 'Check that Ollama and Firefighter are available.')
                else:
                    self.note.configure(text=self.note.cget('text')+'    ·    Finished')
                    if not self.output.strip():
                        self.show('No visible text generated. Try a different prompt.')
                    else:
                        self.history.append((self.pending, self.output.strip()))
                self.task = None
                self.go.configure(text='Send  →', bg=MINT)
        if done:
            temp.cleanup()
        else:
            self.root.after(90, self.poll, job)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        worker(Path(sys.argv[2]))
    else:
        root = tk.Tk()
        App(root)
        root.mainloop()
