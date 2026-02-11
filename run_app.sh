#!/bin/bash
# Script para ejecutar la aplicación Streamlit

echo "🚀 Iniciando aplicación de detección de marcas..."
echo ""

# Verificar que el modelo existe
if [ ! -f "models/best.pt" ]; then
    echo "⚠️  Advertencia: No se encontró models/best.pt"
    echo "   Asegúrate de tener el modelo entrenado en esa ubicación"
    echo ""
fi

# Ejecutar Streamlit
streamlit run src/app/streamlit_app.py --server.port=8501

