#!/usr/bin/env python3
"""Upload the built TurboFit bundles to Hugging Face, then verify them by reading them back.

Upload success is not publication. This script treats "the file exists on the Hub" as unproven until
it re-downloads the artifact and re-hashes it: a bundle whose hash does not match what we built is a
corrupt release, and the card tells people it is safe to trust those hashes.

Usage:
    python3 upload-bundles.py [--namespace sovthpaw] [--private] [--dry-run]
"""
import argparse, hashlib, json, os, sys

from huggingface_hub import HfApi, hf_hub_download

OUT = os.path.expanduser("~/Models/publish")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="sovthpaw")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    api = HfApi()
    who = api.whoami()
    print(f"authenticated as {who['name']} "
          f"(orgs: {[o['name'] for o in (who.get('orgs') or [])]})")

    bundles = sorted(d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d)))
    results = []
    for b in bundles:
        src = os.path.join(OUT, b)
        repo_id = f"{a.namespace}/{b}"
        manifest = json.load(open(os.path.join(src, "manifest.json")))
        expected = manifest["hashes"]
        print(f"\n=== {repo_id}  ({len(expected)} hashed artifacts)")
        if a.dry_run:
            print("    dry run: would create + upload")
            continue
        url = api.create_repo(repo_id, repo_type="model", exist_ok=True, private=a.private)
        print(f"    repo: {url}")
        api.upload_folder(folder_path=src, repo_id=repo_id, repo_type="model",
                          commit_message=f"TurboFit bundle: {b} (base {manifest['base_model']})")
        # Verify: enumerate what the Hub actually holds, then re-download and re-hash every artifact.
        info = api.model_info(repo_id, files_metadata=True)
        remote = {s.rfilename: (s.size or 0) for s in info.siblings}
        print(f"    hub files: {sorted(remote)}")
        verr = []
        for rel, want in expected.items():
            if rel not in remote:
                verr.append(f"{rel}: MISSING on Hub")
                continue
            local = os.path.join(src, rel)
            local_size = os.path.getsize(local)
            if remote[rel] not in (0, local_size):
                verr.append(f"{rel}: size {remote[rel]} != local {local_size}")
                continue
            got = hf_hub_download(repo_id=repo_id, filename=rel, repo_type="model",
                                  force_download=True)
            got_hash = sha256(got)
            if got_hash != want:
                verr.append(f"{rel}: hash {got_hash[:16]} != built {want[:16]}")
            else:
                print(f"    verified {rel:42s} {got_hash[:16]}… {local_size:,} B")
        results.append({"repo": repo_id, "url": str(url), "errors": verr,
                        "files": len(remote), "verified": len(expected) - len(verr)})
        print("    RESULT:", "OK - all artifacts verified by re-download" if not verr else f"FAILED: {verr}")

    print("\n=== summary ===")
    for r in results:
        print(f"{r['repo']:45s} {r['verified']} verified  {r['url']}  "
              f"{'OK' if not r['errors'] else 'ERRORS'}")
    if any(r["errors"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
