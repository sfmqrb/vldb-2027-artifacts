# Ubuntu 24.04 with Python 3.12, the Python packages, and hnswlib and DiskANN with the distance counters.
# bash run_all.sh --docker EXECUTION_LEVEL builds and runs it. By hand:
#
#   docker build -t scalability-artifacts .
#   docker run --rm --init --user $(id -u):$(id -g) -v "$PWD":/work scalability-artifacts quick
#
# Build it on the computer that runs it: hnswlib is compiled for the processor of the build.
#
#   --build-arg MSFONTS=no   without Times New Roman, the font of the paper's figures. The build accepts
#                            its licence, https://corefonts.sourceforge.net/eula.htm, for you.
#   --build-arg TEX=yes      with TeX Live, for --with-paper

FROM ubuntu:24.04

ARG MSFONTS=yes
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends aria2 ca-certificates curl fontconfig fonts-liberation fonts-texgyre \
        g++ git libaio-dev libboost-program-options-dev libomp-dev python3 python3-dev python3-venv unzip wget \
    && if [ "$(dpkg --print-architecture)" = amd64 ]; then \
        apt-get install -y --no-install-recommends libmkl-full-dev; fi \
    && if [ "$MSFONTS" = yes ]; then \
        echo ttf-mscorefonts-installer msttcorefonts/accepted-mscorefonts-eula select true | debconf-set-selections \
        && { apt-get install -y --no-install-recommends ttf-mscorefonts-installer \
            || echo "Times New Roman could not be installed: the figures use Liberation Serif"; }; fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/artifact
COPY requirements.txt run_all.sh ./
COPY distance_counter distance_counter
COPY tests tests
RUN bash run_all.sh setup && rm -rf hnswlib DiskANN build.log run_all.log /root/.cache

ARG TEX=no
RUN if [ "$TEX" = yes ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends cm-super latexmk texlive-bibtex-extra texlive-fonts-extra \
            texlive-fonts-recommended texlive-latex-extra texlive-latex-recommended texlive-pictures \
            texlive-plain-generic texlive-publishers texlive-science \
        && rm -rf /var/lib/apt/lists/*; fi

# any user can run it: --user $(id -u):$(id -g) makes the outputs belong to the caller
ENV ARTIFACT_IMAGE=/opt/artifact HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /work
ENTRYPOINT ["bash", "/work/run_all.sh"]
CMD ["redraw"]
