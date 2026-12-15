"""Fill in the workspace-specific placeholders (YOUR_CATALOG, YOUR_WAREHOUSE_ID, YOUR_GENIE_SPACE_ID) before uploading the demo.

    # write a configured copy (recommended: keeps your git checkout as a clean template)
    python 00_Setup/Configure.py --catalog main --warehouse 1234567890abcdef --genie-space 01ef... --out ../permit_risk_agent_configured

    # or edit this checkout in place
    python 00_Setup/Configure.py --catalog main --warehouse 1234567890abcdef --genie-space 01ef... --in-place

Then upload the configured folder to your workspace (e.g. `databricks workspace import-dir <folder> /Users/<you>/Oil_and_Gas_Permit_Risk_Agent`)
and deploy the app from its 05_Permit_Risk_Desk_App subfolder.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUFFIXES = {".py", ".sql", ".yaml", ".yml"}   # docs (.md) keep the placeholder names
SKIP_DIRS = {".git", "__pycache__", ".venv"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--catalog", required=True, help="Unity Catalog catalog that holds the og_permit_desk schema")
ap.add_argument("--warehouse", required=True, help="SQL warehouse ID")
ap.add_argument("--genie-space", required=True, help="Genie space ID of the 'Operations & HSE' Genie Agent")
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--out", help="Write a configured copy of the project to this folder")
g.add_argument("--in-place", action="store_true", help="Edit the files of this checkout")
args = ap.parse_args()

VALUES = {"YOUR_CATALOG": args.catalog, "YOUR_WAREHOUSE_ID": args.warehouse, "YOUR_GENIE_SPACE_ID": args.genie_space}

target = ROOT
if args.out:
    target = Path(args.out).resolve()
    if target.exists():
        sys.exit(f"{target} already exists - choose a new folder")
    shutil.copytree(ROOT, target, ignore=shutil.ignore_patterns(*SKIP_DIRS))

changed, leftovers = 0, []
for f in sorted(target.rglob("*")):
    if f.suffix not in SUFFIXES or not f.is_file() or SKIP_DIRS & set(f.relative_to(target).parts) or f.name == "Configure.py":
        continue
    text = f.read_text()
    new = text
    for placeholder, value in VALUES.items():
        new = new.replace(placeholder, value)
    if new != text:
        f.write_text(new)
        changed += 1
        print(f"  configured {f.relative_to(target)}")
    if any(p in new for p in VALUES):
        leftovers.append(str(f.relative_to(target)))

print(f"{changed} files configured in {target}")
if leftovers:
    print("Placeholders still present in:", ", ".join(leftovers))
