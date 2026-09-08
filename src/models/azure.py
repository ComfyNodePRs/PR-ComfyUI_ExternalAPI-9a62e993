from .openai import _SoraModel


class AzureModel(_SoraModel):
    PROVIDER = "azure"
