import re, datetime
path="evaluation.log"
ts=[]
pat=re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")
with open(path,'r',errors='ignore') as f:
    for line in f:
        m=pat.match(line)
        if m:
            ts.append(datetime.datetime.fromisoformat(m.group(1)+" "+m.group(2)))
if len(ts)<2:
    print("No timestamps found at line start. Use /usr/bin/time next run.")
else:
    print("QA runtime(s) =", (ts[-1]-ts[0]).total_seconds())