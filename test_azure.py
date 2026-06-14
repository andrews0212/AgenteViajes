import os
from dotenv import load_dotenv

load_dotenv()

print("=== Verificando Configuración de Azure ===\n")

vars_to_check = {
    "AZURE_OPENAI_API_KEY": "API Key",
    "AZURE_OPENAI_ENDPOINT": "Endpoint",
    "AZURE_OPENAI_API_VERSION": "API Version",
    "AZURE_OPENAI_DEPLOYMENT_NAME": "Deployment Name"
}

for var, label in vars_to_check.items():
    value = os.environ.get(var)
    if value:
        if var == "AZURE_OPENAI_API_KEY":
            print(f"✓ {label}: {value[:10]}...***")
        else:
            print(f"✓ {label}: {value}")
    else:
        print(f"✗ {label}: NO CONFIGURADO")

print("\n=== Intentando conectar a Azure ===\n")

try:
    from langchain_openai import AzureChatOpenAI

    llm = AzureChatOpenAI(
        api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION"),
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
        deployment_name=os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME"),
        temperature=0
    )

    response = llm.invoke("Hola, ¿cómo estás?")
    print(f"✓ Conexión exitosa!\n")
    print(f"Respuesta: {response.content}")

except Exception as e:
    print(f"✗ Error de conexión:\n{type(e).__name__}: {e}")
