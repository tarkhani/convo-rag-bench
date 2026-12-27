# convo-rag-bench job, pushed by `zoo ... --target kaggle`.
# The code and config come from the private dataset __DATASET__ (attached to this notebook);
# this file only says what to run. Results go to /kaggle/working/out; fetch them with `zoo remote pull`.

COMMANDS = __COMMANDS__
LLM_MODELS = __MODELS__        # pulled into Ollama on the notebook's GPU
COMMAND_TIMEOUT_MIN = __TIMEOUT__     # a command still running after this is stopped; the next one still runs
BUNDLE = "__HASH__"   # version of the code + data this job expects
OLLAMA_VERSION = "__OLLAMA__"   # "" = the latest release; the version used is recorded in every result

import glob, os, shutil, sys, zipfile

if OLLAMA_VERSION:
    os.environ["RAGZOO_OLLAMA_VERSION"] = OLLAMA_VERSION

WORK = "/tmp/ragzoo"   # not under /kaggle/working: Kaggle keeps that as output, and only out/ should come back
found = glob.glob("/kaggle/input/**/ragzoo_bundle.zip", recursive=True)
if found:
    zipfile.ZipFile(found[0]).extractall(WORK)
else:   # Kaggle may have unpacked the zip into a folder
    src = glob.glob("/kaggle/input/**/ragzoo/remote/kaggle_job.py", recursive=True)
    if not src:
        sys.exit("The ragzoo dataset is not attached to this notebook. Push the job again with `zoo ... --target kaggle`.")
    shutil.copytree(src[0].rsplit("/ragzoo/", 1)[0], WORK, dirs_exist_ok=True)
got = open(f"{WORK}/BUNDLE_HASH").read().strip()
if got != BUNDLE:
    sys.exit(f"The attached dataset has code version {got}, this job needs {BUNDLE}. Kaggle may still be "
             "processing the upload: wait a minute and push again.")

sys.path.insert(0, WORK)
from ragzoo.remote.kaggle_job import main

main(COMMANDS, LLM_MODELS, COMMAND_TIMEOUT_MIN, WORK)   # exit code and timings: out/job.json
