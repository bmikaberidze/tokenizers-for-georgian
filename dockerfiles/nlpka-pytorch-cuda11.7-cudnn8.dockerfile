# nvidia-smi
# nvidia-container-toolkit --version
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-devel

# Create working directory
ENV WORKDIR=/nlpka_runner
WORKDIR ${WORKDIR}

# Activate new env and install requirenments
COPY ../requirements/nlpka.pip.require.txt .
RUN pip install --upgrade pip
RUN pip install -r nlpka.pip.require.txt
# RUN pip install -r nlpka.pip.require.txt --use-feature=2020-resolver

# Install additional packages
RUN apt-get install -y apt-transport-https ca-certificates
RUN apt-get update -y && \
    apt-get install -y --no-install-recommends strace && \
    apt-get clean

# Copy the local project files into the Docker image:
# COPY ../ .

# Check if CUDA is available:
CMD [ "/bin/bash", "-c",  "python -c \"import torch; print(f'CUDA is available: {torch.cuda.is_available()}')\"" ]


# Podman Commands ======== >
#
# podman build -f dockerfiles/nlpka-pytorch-cuda11.7-cudnn8.dockerfile -t nlpka-pytorch-cuda11.7-cudnn8:latest .
# podman run --device nvidia.com/gpu=all --group-add keep-groups --runtime=/usr/bin/crun --security-opt label=type:nvidia_container_t -v $PWD:/nlpka_runner:z -it --rm nlpka-pytorch-cuda11.7-cudnn8:latest bash
# podman run --device nvidia.com/gpu=all --group-add keep-groups --runtime=/usr/bin/crun --security-opt label=type:nvidia_container_t -v ~/Documents/site-packages:/opt/conda/lib/python3.10/site-packages -v $PWD:/nlpka_runner:z -it --rm nlpka-pytorch-cuda11.7-cudnn8:latest bash
# podman run \
#     --device nvidia.com/gpu=all \
#     --group-add keep-groups \
#     --runtime=/usr/bin/crun \
#     --security-opt label=type:nvidia_container_t \
#     -v ~/Documents/site-packages:/opt/conda/lib/python3.10/site-packages \
#     -v $PWD:/nlpka_runner:z -it --rm nlpka-pytorch-cuda11.7-cudnn8:latest bash
# 
# podman container cp objective_leavitt:/opt/conda/lib/python3.10/site-packages ~/Documents/site-packages
# 
# podman login -u besom 
# podman image tag nlpka-pytorch-cuda11.7-cudnn8:latest besom/nlpka-pytorch-cuda11.7-cudnn8:latest
# podman image push besom/nlpka-pytorch-cuda11.7-cudnn8:latest
# 
# --security-opt label=disable
# 
# 
# Free up the space
# 
# podman system prune -a && restorecon -RvF ~/.local && df -h ~/ 
# podman system reset && df -h ~/ 
## rm -r ~/.local/share/containers
# 
# df -h ~/                                          # Check that your home folder is mapped to an additional disk.
# du -sh ~/                                         # Shows the size of youre home folder.
# du -sh ~/*                                        # Shows the sizes of folders and files in youre home folder.
# du -h --max-depth=1 ~ | sort -hr                  # lagre dirs
# find ~ -type f -size +1000M -exec ls -lh {} +     # large files

# nvidia-container-toolkit --version
# 
# nvidia-smi 
# watch -n 1 nvidia-smi
# nvidia-smi -L
# nvidia-smi -L
# nvidia-smi nvlink -s
# nvidia-smi topo -m

# # # ------------------- PEGASUS -------------------- # # #
# 
### List existing squash images
# ls -1 /enroot/
# 

### Modify an existing image 
# srun --mem=100000 \
#     --container-image=/enroot/nvcr.io_nvidia_pytorch_24.08-py3.sqsh \
#     --container-save=/netscratch/bmikaberidze/nlpka.nvcr.io_nvidia_pytorch_24.08-py3.sqsh \
#     --container-mounts=/netscratch/bmikaberidze:/netscratch/bmikaberidze,/fscratch/bmikaberidze:/fscratch/bmikaberidze,"$(pwd)":"$(pwd)" \
#     --container-workdir="$(pwd)" \
#     --pty /bin/bash
# # 
# pip install --upgrade pip && \
# pip install -r requirements/nlpka.pip.require.v.txt && \
# apt-get update -y && \
# apt-get install -y --no-install-recommends strace && \
# apt-get clean
# # 
# ls -l /enroot/nvcr.io_nvidia_pytorch_24.08-py3.sqsh
# ls -l /netscratch/bmikaberidze/nlpka.nvcr.io_nvidia_pytorch_24.08-py3.sqsh
# # Convert your history to an install script
# srun \
#   --container-image=/netscratch/bmikaberidze/nlpka.nvcr.io_nvidia_pytorch_24.08-py3.sqsh \
#   bash -c 'fc -l -n' | sed 's/^\s*//' > install.sh

### Docker Hub image to squashfs
# srun \
#     --mem=64000 \
#     enroot import \
#     -o /netscratch/bmikaberidze/nlpka-pytorch-cuda11.7-cudnn8:latest.sqsh \
#     docker://besom/nlpka-pytorch-cuda11.7-cudnn8:latest

#
### Build custom Docker / OCI images
### Build the image into the enroot container and save it as a squashfs file:
# srun \
#     --mem=164000 \
#     --container-image=/enroot/podman+enroot.sqsh \
#     --container-mounts=/dev/fuse:/dev/fuse,/netscratch/bmikaberidze:/netscratch/bmikaberidze,/fscratch/bmikaberidze:/fscratch/bmikaberidze,"`pwd`":"`pwd`" \
#     --container-workdir="`pwd`" \
#     --pty bash
#
# podman build -f dockerfiles/nlpka-pytorch-cuda11.7-cudnn8.dockerfile -t nlpka-pytorch-cuda11.7-cudnn8:latest .
# enroot import -o /netscratch/bmikaberidze/nlpka-pytorch-cuda11.7-cudnn8.sqsh podman://nlpka-pytorch-cuda11.7-cudnn8
#
### Run the enroot container:
# srun --container-image=/netscratch/bmikaberidze/nlpka-pytorch-cuda11.7-cudnn8.sqsh --container-workdir="`pwd`" --container-mounts="`pwd`":"`pwd`" --pty /bin/bash
#
# scp -r /Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/all/text_near/subset/0.2 bmikaberidze@login1.pegasus.kl.dfki.de:/home/bmikaberidze/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/all/text_near/subset/0.2



##############################

# srun -p batch -w kusel -N 1 -c 1 -G 0 --ntasks-per-node=1 --mem 50000 -K \
# srun -p H100 -w serv-3343 -N 1 -c 32 -G 0 --ntasks-per-node=1 --mem 400000 -K \
#     --container-image=/netscratch/bmikaberidze/nlpka.nvcr.io_nvidia_pytorch_24.08-py3.sqsh \
#     --container-mounts=/dev/fuse:/dev/fuse,/netscratch/bmikaberidze:/netscratch/bmikaberidze,/fscratch/bmikaberidze:/fscratch/bmikaberidze,"`pwd`":"`pwd`" \
#     --container-workdir="`pwd`" \
#     --pty python -m nlpka.datasets.scripts.run_many_preproc_chain preprocess
#     # --pty python -m nlpka.tokenizers.scripts.train_many
#     # --time 04:00:00 \
#     # --pty /bin/bash


# -n, --ntasks=ntasks         number of tasks to run
#     --ntasks-per-node=n     number of tasks to invoke on each node
# -N, --nodes=N               number of nodes on which to run (N = min[-max])
# -c, --cpus-per-task=ncpus   number of cpus required per task
#     --cpus-per-gpu=n        number of CPUs required per allocated GPU
# -G, --gpus=n                count of GPUs required for the job
#     --gpus-per-node=n       number of GPUs required per allocated node
#     --gpus-per-task=n       number of GPUs required per spawned task
#     --mem=MB                minimum amount of real memory
#     (--mem-per-gpu=MB)      DO NOT USE, BUGGY!
#                             real memory required per allocated GPU
#     --mem-per-cpu=MB        maximum amount of real memory per allocated
#                             cpu required by the job.
#                             --mem >= --mem-per-cpu if --mem is specified.
#     --time=1-00:00          job runtime limit [d-hh:mm] (default 7 days for
#                             non-privileged partitions, 1-3 for A100)
#     -K, --kill-on-bad-exit      kill the job if any task terminates with a
#                                 non-zero exit code


# CONNECT:
#     ssh bmikaberidze@login1.pegasus.kl.dfki.de
#     ssh bmikaberidze@login2.pegasus.kl.dfki.de
#     ssh bmikaberidze@login3.pegasus.kl.dfki.de
#     U: bmikaberidze 