"""
Asistente de Procedimientos de Recepcion
Proyecto de Inteligencia Artificial

Busca el procedimiento mas parecido a la pregunta del usuario usando
TF-IDF y similitud coseno (scikit-learn).

Ejecutar:
    pip install streamlit scikit-learn
    streamlit run asistente_recepcion.py
"""

import unicodedata

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# BASE DE CONOCIMIENTO
# Procedimientos de ejemplo. Reemplazar con los procedimientos reales.
# "palabras_clave" ayuda a que el sistema reconozca otras formas de preguntar.
# ---------------------------------------------------------------------------
PROCEDIMIENTOS = [
    {
        "titulo": "Check-in de huesped",
        "palabras_clave": "llegada registro entrada huesped llega reservacion check in registrar",
        "pasos": [
            "Saludar al huesped y solicitar su identificacion oficial y el nombre de la reservacion.",
            "Buscar la reservacion en el sistema y confirmar fechas, tipo de habitacion y tarifa.",
            "Solicitar una tarjeta de credito o deposito para garantia de gastos incidentales.",
            "Hacer firmar la tarjeta de registro al huesped.",
            "Asignar la habitacion, codificar las llaves y explicar horario de desayuno y wifi.",
        ],
    },
    {
        "titulo": "Check-out de huesped",
        "palabras_clave": "salida checkout check out se va entregar llaves cuenta final factura",
        "pasos": [
            "Pedir el numero de habitacion y recoger las llaves.",
            "Revisar la cuenta con el huesped y confirmar cargos adicionales.",
            "Cobrar el saldo pendiente con el metodo de pago registrado o el que el huesped indique.",
            "Preguntar si requiere factura y emitirla con sus datos fiscales.",
            "Agradecer la estancia e invitarlo a regresar.",
        ],
    },
    {
        "titulo": "Salida tardia (late checkout)",
        "palabras_clave": "late checkout salida tarde quedarse mas tiempo extender hora salida",
        "pasos": [
            "Verificar la ocupacion del dia y si la habitacion tiene llegada asignada.",
            "Si hay disponibilidad, ofrecer la salida tardia segun la politica y tarifa del hotel.",
            "Registrar la nueva hora de salida en el sistema.",
            "Avisar a ama de llaves del cambio de horario.",
        ],
    },
    {
        "titulo": "Tarjeta declinada",
        "palabras_clave": "tarjeta rechazada declinada no pasa pago fallido no autoriza cobro rechazado",
        "pasos": [
            "Informar al huesped de forma discreta que la tarjeta no fue autorizada.",
            "Intentar de nuevo una sola vez por si fue un error de la terminal.",
            "Solicitar otra tarjeta o un pago en efectivo.",
            "No entregar llaves hasta tener una garantia de pago.",
            "Si no hay forma de pago, comunicarse con el gerente en turno.",
        ],
    },
    {
        "titulo": "Cambio de habitacion",
        "palabras_clave": "cambiar habitacion mover cuarto otra habitacion queja cuarto cambio",
        "pasos": [
            "Escuchar el motivo del cambio y ofrecer una disculpa si aplica.",
            "Buscar una habitacion disponible y limpia del mismo tipo o superior.",
            "Hacer el movimiento en el sistema y codificar las llaves nuevas.",
            "Recoger las llaves anteriores y avisar a ama de llaves y mantenimiento si aplica.",
        ],
    },
    {
        "titulo": "No show (huesped que no llego)",
        "palabras_clave": "no show no llego no se presento reservacion sin llegada cancelar no vino",
        "pasos": [
            "Al cierre del dia, revisar las reservaciones garantizadas que no llegaron.",
            "Intentar contactar al huesped por telefono o correo.",
            "Aplicar el cargo de no show segun la politica de la reservacion.",
            "Marcar la reservacion como no show en el sistema y dejar nota.",
        ],
    },
    {
        "titulo": "Queja de huesped",
        "palabras_clave": "queja cliente molesto enojado reclamo problema inconformidad ruido mal servicio",
        "pasos": [
            "Escuchar al huesped sin interrumpir y mantener la calma.",
            "Ofrecer una disculpa y confirmar que entendiste el problema.",
            "Proponer una solucion dentro de tus facultades.",
            "Si la solucion esta fuera de tus facultades, llamar al gerente en turno.",
            "Registrar la queja y la solucion en la bitacora.",
        ],
    },
    {
        "titulo": "Llave que no funciona",
        "palabras_clave": "llave no abre tarjeta llave no funciona puerta no abre recodificar",
        "pasos": [
            "Pedir identificacion para confirmar que es el huesped registrado.",
            "Recodificar la llave en el codificador.",
            "Si sigue sin funcionar, revisar la bateria de la cerradura con mantenimiento.",
            "Acompañar al huesped si es necesario para confirmar que la puerta abre.",
        ],
    },
    {
        "titulo": "Objetos olvidados",
        "palabras_clave": "objeto olvidado perdido dejo algo cosas olvidadas perdidos encontrado cargador celular ropa lentes cuarto habitacion",
        "pasos": [
            "Registrar el objeto en la bitacora de objetos olvidados con fecha y habitacion.",
            "Guardar el objeto en el area designada.",
            "Si el huesped llama, confirmar la descripcion antes de entregarlo.",
            "Para envios, acordar con el huesped el metodo y costo.",
        ],
    },
    {
        "titulo": "Solicitud de factura",
        "palabras_clave": "factura facturar datos fiscales rfc comprobante cfdi",
        "pasos": [
            "Solicitar los datos fiscales completos del huesped.",
            "Verificar que la cuenta este pagada.",
            "Emitir la factura en el sistema y revisar que los datos sean correctos.",
            "Enviarla al correo del huesped o entregarla impresa.",
        ],
    },
]

# Palabras comunes que no ayudan a distinguir procedimientos
PALABRAS_VACIAS = [
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "a", "en", "y", "o", "que", "se", "por", "para", "con", "su", "sus", "es",
    "lo", "le", "les", "me", "mi", "si", "como", "hago", "hacer", "debo",
    "cuando", "hay", "esta", "este", "quiere", "tengo",
]

UMBRAL = 0.12  # similitud minima para considerar una respuesta valida


def normalizar(texto):
    """Convierte a minusculas y quita acentos."""
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


@st.cache_resource
def entrenar_modelo():
    """Crea la matriz TF-IDF a partir de los procedimientos."""
    documentos = [
        f"{p['titulo']} {p['palabras_clave']} {' '.join(p['pasos'])}"
        for p in PROCEDIMIENTOS
    ]
    vectorizador = TfidfVectorizer(preprocessor=normalizar, stop_words=PALABRAS_VACIAS)
    matriz = vectorizador.fit_transform(documentos)
    return vectorizador, matriz


def buscar(pregunta, vectorizador, matriz):
    """Regresa el procedimiento mas parecido y su puntuacion."""
    vector_pregunta = vectorizador.transform([pregunta])
    puntuaciones = cosine_similarity(vector_pregunta, matriz)[0]
    indice = puntuaciones.argmax()
    return PROCEDIMIENTOS[indice], puntuaciones[indice]


# ---------------------------------------------------------------------------
# INTERFAZ
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Asistente de Recepcion", page_icon=None)
st.title("Asistente de Procedimientos de Recepcion")
st.write("Escribe tu duda y el sistema te muestra el procedimiento a seguir.")

vectorizador, matriz = entrenar_modelo()
pregunta = st.text_input("Pregunta", placeholder="Ejemplo: que hago si la tarjeta no pasa")

if pregunta:
    procedimiento, puntuacion = buscar(pregunta, vectorizador, matriz)
    if puntuacion < UMBRAL:
        st.warning("No encontre un procedimiento para esa pregunta. Consulta con el gerente en turno.")
    else:
        st.subheader(procedimiento["titulo"])
        for numero, paso in enumerate(procedimiento["pasos"], start=1):
            st.write(f"{numero}. {paso}")
        st.caption(f"Similitud: {puntuacion:.2f}")

with st.expander("Ver todos los procedimientos"):
    for p in PROCEDIMIENTOS:
        st.write(f"- {p['titulo']}")
