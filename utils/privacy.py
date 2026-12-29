"""Make post data safer to publish and drop posts too young to compare."""
import hashlib, re, secrets
import pandas as pd

COLLECTED_ON = pd.Timestamp("2026-12-29", tz="UTC")  # update after every new collection
MIN_AGE_DAYS = 30
TOPICS = set("skincare sunscreen spf beauty makeup hair fashion outfit style college hostel student "
             "campus fitness gym workout food recipe tech phone laptop gadget review tutorial haul "
             "travel study exam lifestyle vlog".split())
_SALT = secrets.token_hex(16)  # never saved, so IDs cannot be reversed


def public_safe(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    when = pd.to_datetime(d["post_date"], utc=True)
    d = d[when <= COLLECTED_ON - pd.Timedelta(days=MIN_AGE_DAYS)].copy()
    d["post_date"] = pd.to_datetime(d["post_date"], utc=True).dt.floor("h")
    d["post_id"] = ["P" + hashlib.sha256((_SALT + str(x)).encode()).hexdigest()[:12] for x in d["post_id"]]
    d["caption"] = [" ".join(w for w in re.findall(r"[a-z]+", str(c).lower()) if w in TOPICS)
                    for c in d["caption"]]
    d["follower_count"] = d["follower_count"].map(lambda v: float(f"{v:.2g}") if pd.notna(v) else v)
    return d.reset_index(drop=True)
