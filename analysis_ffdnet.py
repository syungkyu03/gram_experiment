"""Analyze the GenImage FFDNet residual experiment and its paired controls."""

from analysis_vae import main as analyze


if __name__ == '__main__':
    analyze(model_kind='ffdnet')
