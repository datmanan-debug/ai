import os
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
import datetime
import pandas as pd

# 1. إعدادات الصفحة الأساسية والتصميم
st.set_page_config(page_title="Engineering Titans - Medical System", layout="centered")

st.markdown("""
<style>
    .center-text { text-align: center; }
    .main-title { text-align: center; font-size: 32px; font-weight: bold; color: #1E3A8A; margin-bottom: 20px; }
    .footer-text { text-align: center; font-size: 18px; margin-top: 30px; font-style: italic; color: #6B7280; }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #FFF1F2;
        border: 1px solid #FDA4AF;
        color: #9F1239;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# 2. قاموس اللغات (عربي / انجليزي)
LANGUAGES = {
    "English": {
        "title": "Engineering Titans",
        "login_header": "Doctor / Hospital Login",
        "email": "Email Address",
        "password": "Password",
        "login_btn": "Login",
        "logout_btn": "Logout",
        "patient_header": "Patient Demographics",
        "p_name": "Patient Full Name",
        "p_age": "Age",
        "p_phone": "Phone Number",
        "p_history": "Family Medical History",
        "upload_header": "Upload Mammogram Scan",
        "upload_btn": "Choose a mammogram image...",
        "result_header": "Diagnostic Result",
        "processing": "Analyzing scan...",
        "footer": "Your Health Matters",
        "sidebar_title": "Control Panel",
        "sidebar_data": "Patient Database (Excel View)",
        "sidebar_support": "Contact Support",
        "support_msg": "Describe the issue you encountered",
        "send_btn": "Send Message",
        "support_success": "Your message has been sent to support successfully.",
        "table_time": "Date & Time",
        "no_data": "No patient records available yet."
    },
    "العربية": {
        "title": "انجنيرنك تايتنز",
        "login_header": "تسجيل دخول الدكتور / المستشفى",
        "email": "البريد الإلكتروني",
        "password": "كلمة المرور",
        "login_btn": "تسجيل الدخول",
        "logout_btn": "تسجيل الخروج",
        "patient_header": "بيانات المريض",
        "p_name": "اسم المريض الثلاثي",
        "p_age": "العمر",
        "p_phone": "رقم الهاتف",
        "p_history": "التاريخ العائلي المرضي",
        "upload_header": "تحميل صورة الماموغرام",
        "upload_btn": "اختر صورة الأشعة...",
        "result_header": "الناتج",
        "processing": "جاري تحليل الأشعة...",
        "footer": "صحتك تهمنه",
        "sidebar_title": "لوحة التحكم",
        "sidebar_data": "قاعدة بيانات المرضى (عرض إكسل)",
        "sidebar_support": "مراسلة الدعم الفني",
        "support_msg": "اكتب الخطأ الذي واجهك هنا",
        "send_btn": "إرسال الرسالة",
        "support_success": "تم إرسال رسالتك إلى الدعم الفني بنجاح.",
        "table_time": "الوقت والتاريخ",
        "no_data": "لا توجد سجلات مرضى حالياً."
    }
}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "patient_records" not in st.session_state:
    st.session_state.patient_records = []

lang_choice = st.selectbox("Language / اللغة", ["العربية", "English"])
text = LANGUAGES[lang_choice]

if lang_choice == "العربية":
    st.markdown("<style>body { direction: rtl; text-align: right; }</style>", unsafe_allow_html=True)
else:
    st.markdown("<style>body { direction: ltr; text-align: left; }</style>", unsafe_allow_html=True)

# 4. تحميل الموديل الحقيقي بدقة (مع تتبع الخطأ إن وُجد لحله مباشرة)
@st.cache_resource
def load_my_model():
    try:
        return keras.models.load_model('breast_cancer_cnn.keras')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_my_model()

# الفحص الصارم: إذا لم يتم تحميل الموديل، يتوقف التطبيق فوراً بناءً على طلبك لضمان مصداقية الفحص
if model is None:
    st.stop()

# --- القائمة الجانبية (3 خطوط) ---
with st.sidebar:
    st.title(text["sidebar_title"])
if st.session_state.logged_in:
        st.subheader(text["sidebar_data"])
        if len(st.session_state.patient_records) > 0:
            df = pd.DataFrame(st.session_state.patient_records)
            st.dataframe(df)
        else:
            st.info(text["no_data"])
        
        st.write("---")
        st.subheader(text["sidebar_support"])
        support_text = st.text_area(text["support_msg"], key="support_box")
        if st.button(text["send_btn"]):
            if support_text.strip() != "":
                st.success(text["support_success"])
                st.session_state.support_box = ""
        
        st.write("---")
        if st.button(text["logout_btn"]):
            st.session_state.logged_in = False
            st.rerun()

# --- الواجهة الرئيسية للموقع ---
st.markdown(f'<div class="main-title">{text["title"]}</div>', unsafe_allow_html=True)

if not st.session_state.logged_in:
    st.markdown(f'<h3 class="center-text">{text["login_header"]}</h3>', unsafe_allow_html=True)
    email_input = st.text_input(text["email"], placeholder="doctor@hospital.com")
    password_input = st.text_input(text["password"], type="password")
    
    if st.button(text["login_btn"], use_container_width=True):
        if "@" in email_input and "." in email_input and len(password_input) >= 4:
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Please enter a valid email address and password / يرجى إدخال بريد إلكتروني وكلمة مرور صالحة")

else:
    st.markdown(f'<h3 class="center-text">{text["patient_header"]}</h3>', unsafe_allow_html=True)
    p_name = st.text_input(text["p_name"])
    p_age = st.text_input(text["p_age"])
    p_phone = st.text_input(text["p_phone"])
    p_history = st.text_area(text["p_history"])
    
    st.write("---")
    
    st.markdown(f'<h3 class="center-text">{text["upload_header"]}</h3>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(text["upload_btn"], type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="", use_container_width=True)
        
        if st.button("Run Diagnostic Scan / بدء الفحص الفوري", use_container_width=True):
            st.write(text["processing"])
            
            # تجهيز الصورة للموديل الحقيقي
            img_resized = image.resize((224, 224))
            img_array = np.array(img_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # الاستدعاء الحقيقي والتنبؤ من ملف الـ .keras الخاص بكم
            prediction = model.predict(img_array, verbose=0)
            score = prediction[0][0] if isinstance(prediction, np.ndarray) and len(prediction.shape) > 1 else prediction[0]
            
            if score > 0.5:
                diagnosis = "Malignant / خبيث"
            else:
                diagnosis = "Benign / حميد"
            
            # حفظ السجل الحالي لجدول الإكسل
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            record = {
                text["p_name"]: p_name,
                text["p_age"]: p_age,
                text["p_phone"]: p_phone,
                text["p_history"]: p_history,
                text["result_header"]: diagnosis,
                text["table_time"]: current_time
            }
            st.session_state.patient_records.append(record)
            
            st.markdown(f'<h3 class="center-text">{text["result_header"]}</h3>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-box">{diagnosis}</div>', unsafe_allow_html=True)
            
    st.markdown(f'<div class="footer-text">{text["footer"]}</div>', unsafe_allow_html=True)