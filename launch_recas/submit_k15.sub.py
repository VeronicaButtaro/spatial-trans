universe = vanilla
executable = run_k5.sh
arguments = --models RGAT - -no_ensemble - -results_dir output /RGAT_K15

output = console_$(ClusterId).$(ProcId).out
error = err_$(ClusterId).$(ProcId).err
log = log_$(ClusterId).$(ProcId).log

request_cpus = 4
request_memory = 64 GB
request_disk = 256 GB
request_gpus = 1

+HPC = true

requirements = Machine != "wn-gpu-fair-1-4-16.recas.ba.infn.it"