# Source after the Ascend entrypoint has configured its native libraries and compilers.
# Vendor diagnostic tools use the original shell and the base Python environment.
unset PYTHONPATH
export VIRTUAL_ENV=/opt/colossalai-ci/venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONNOUSERSITE=1
