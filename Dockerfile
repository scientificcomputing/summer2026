FROM ghcr.io/fenics/dolfinx/lab@sha256:ce646f5b359e60bdd3af040fc1240236df6281786a96ff86274a2e0b744bea25
RUN python3 -m pip install --no-build-isolation scifem==0.20.2 matplotlib
WORKDIR /root/shared
ENTRYPOINT []
CMD ["bash"]