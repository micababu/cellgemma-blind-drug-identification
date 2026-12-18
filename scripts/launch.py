"""Detach a single local workflow in the current user's logged-in session."""
import fcntl
import subprocess
from pathlib import Path
import time
root=Path.cwd()
with open('logs/workflow.lockfile','a+') as lock, open('logs/runner.log','ab') as out:
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('Workflow is already active.')
        raise SystemExit(0)
    proc=subprocess.Popen(['/usr/bin/caffeinate','-i','/bin/zsh',str(root/'scripts/workflow.sh')],
        cwd=root,start_new_session=True,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
        pass_fds=(lock.fileno(),))
    Path('logs/worker.pid').write_text(str(proc.pid))
    time.sleep(2)
    if proc.poll() is not None:raise RuntimeError('Check logs/runner.log and logs/workflow.log')
    print('Local worker PID',proc.pid)
