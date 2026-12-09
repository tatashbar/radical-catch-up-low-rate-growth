# regenerate each segment's .log from its JSON (same line format as p0run.Run.line); the JSON is the record.
import glob, json, p0run as P
for f in glob.glob('cert_p0_N200_r*.json'):
    d = json.load(open(f)); R = P.Run.__new__(P.Run); R.base = f[:-5]; R.log = d['intervals']; R.write_log()
    print(f, len(d['intervals']))
