"""A small GPU job daemon. Jobs are files in queue/todo, each one shell command (the file name is the job's name,
and names sort by priority). A job runs on a GPU of GPUS that this daemon is not using and whose memory is free,
with CUDA_VISIBLE_DEVICES set, its output in queue/logs/NAME.log. Finished jobs move to queue/done or queue/failed.
    python gpud.py 1,2,3,4      (stop it by creating queue/STOP)"""
import os, subprocess, sys, time

Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), "queue")
gpus = sys.argv[1].split(",")
running = {}                                   # gpu -> (name, process, start time)

def free_memory():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {l.split(",")[0].strip(): int(l.split(",")[1]) < 1500 for l in out.strip().splitlines()}

while not os.path.exists(os.path.join(Q, "STOP")):
    for g, (name, proc, t0) in list(running.items()):
        rc = proc.poll()
        if rc is not None:
            os.replace(os.path.join(Q, "running", name), os.path.join(Q, "done" if rc == 0 else "failed", name))
            print(f"gpu {g} {name} rc={rc} {time.time() - t0:.0f}s", flush=True)
            del running[g]
    todo = sorted(os.listdir(os.path.join(Q, "todo")))
    if todo:
        free = free_memory()
        for g in gpus:
            if g in running or not free.get(g) or not todo:
                continue
            name = todo.pop(0)
            cmd = open(os.path.join(Q, "todo", name)).read().strip()
            os.replace(os.path.join(Q, "todo", name), os.path.join(Q, "running", name))
            log = open(os.path.join(Q, "logs", name + ".log"), "w")
            running[g] = (name, subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),
                                                 stdout=log, stderr=subprocess.STDOUT), time.time())
            time.sleep(20)                     # let the job claim its memory before the next GPU is judged
    time.sleep(10)
print("stopped", flush=True)
