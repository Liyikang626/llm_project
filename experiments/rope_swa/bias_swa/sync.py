"""Fetch run metadata, logs and scores, but keep model checkpoints on the cluster."""
from pathlib import Path, PurePosixPath
import io,sys,subprocess,tarfile,os
base=Path(__file__).resolve().parent
remote='projects/assignment-3/bias_swa_01a2b6a6.4mgt0Rr9'
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','llm-head']
status=subprocess.check_output(ssh+[f"""cd ~/{remote} && date && squeue -r -u "$USER" -o '%.17i %.14j %.10T %.11l %.19E %.19S %.15R' | grep -E 'JOBID|191712|191718|191724|191726|191727'
sacct -X -P -n -j 191712,191718,191724,191726,191727 -o JobID,State,Elapsed,Start,End,ExitCode
"""],text=True)
print(status,flush=True)
(base/'queue.txt').write_text(status)
cmd=f"""set -eo pipefail
cd ~/{remote}
test "$(cat array.id)" = 191712
find . -type f \\( -name '*.id' -o -name '*.log' -o -name 'recipe.json' -o -name '*.jsonl' -o -path './metrics/*/*.json' -o -path './metrics/*/*.csv' -o -path './report/selection.json' \\) -not -path './reference_C/*' -not -path './mpl_check/*' -print0 | tar --ignore-failed-read --null -cf - -T -
"""
buf=subprocess.check_output(ssh+[cmd])
with tarfile.open(fileobj=io.BytesIO(buf)) as tar:
    for x in tar:
        p=PurePosixPath(x.name)
        if not x.isfile() or p.is_absolute() or '..' in p.parts or p.suffix not in {'.id','.log','.json','.jsonl','.csv'}: raise ValueError(x.name)
        if len(p.parts)>1 and p.parts[0] not in {'report','runs','smoke','metrics'}: raise ValueError(x.name)
        f=base/p
        if not f.resolve().is_relative_to(base): raise ValueError(x.name)
        f.parent.mkdir(parents=True,exist_ok=True)
        tmp=f.with_suffix(f.suffix+'.download')
        tmp.write_bytes(tar.extractfile(x).read())
        tmp.replace(f)
subprocess.run([sys.executable,'-B',str(base/'aggregate.py'),'--stage','refresh',*sys.argv[1:]],check=True)
