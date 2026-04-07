# .devcontainer/Dockerfile
FROM node:20


# 1. System Dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential pkg-config curl libssl-dev git sudo ca-certificates \
   && rm -rf /var/lib/apt/lists/*
# 2. Permissions & Rust Setup
RUN echo "node ALL=(root) NOPASSWD: ALL" > /etc/sudoers.d/yolo && chmod 0440 /etc/sudoers.d/yolo

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
RUN curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal --default-toolchain stable \
 && /opt/cargo/bin/rustup component add clippy rustfmt
ENV PATH=${CARGO_HOME}/bin:$PATH
RUN chown -R node:node ${RUSTUP_HOME} ${CARGO_HOME}
RUN mkdir -p /workspace/src/.claude /home/node/.claude /usr/local/share/npm-global && \
    ln -snf /workspace/src/.claude /workspace/.claude && \
    chown -R node:node /home/node/.claude /usr/local/share/npm-global

# 6. Global NPM & Permanent Environment
##//key: THIS is what was missing. It tells Node where to find 'dotenv' 
##//key: globally so your test command doesn't throw MODULE_NOT_FOUND.
ENV NPM_CONFIG_PREFIX=/usr/local/share/npm-global
ENV NODE_PATH=/usr/local/share/npm-global/lib/node_modules
ENV PATH=$PATH:/usr/local/share/npm-global/bin:${CARGO_HOME}/bin

RUN npm install -g @anthropic-ai/claude-code dotenv



USER node
WORKDIR /workspace