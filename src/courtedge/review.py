"""Approve or reject an experiment. Usage: python -m courtedge.review [ID approve|reject "your note"]"""
import getpass, sys
from .db import connect
from .experiments import decide

if len(sys.argv) >= 3 and sys.argv[2] in ("approve", "reject"):
    try: print(decide(int(sys.argv[1]), sys.argv[2] == "approve", getpass.getuser(), " ".join(sys.argv[3:])))
    except (LookupError, ValueError) as e: sys.exit(str(e.args[0]))
elif len(sys.argv) == 1:
    with connect() as c:
        for e in c.execute("SELECT * FROM experiments ORDER BY id").fetchall():
            print(f"#{e['id']} [{e['status']}] {'PASSED' if e['passed'] else 'did not pass'}  change {e['change']:+.5f} ({e['change_low']:+.5f} to {e['change_high']:+.5f})  {e['hypothesis']}")
else: sys.exit(__doc__)
