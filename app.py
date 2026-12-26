import streamlit as st
import cv2, numpy as np, io, sqlite3, pandas as pd
from PIL import Image
from google import genai
from gtts import gTTS
from datetime import datetime, timedelta

st.set_page_config(page_title="MediScript AI", page_icon="💊", layout="wide")

DB_NAME = 'mediscript_v2.db'

def init_db():
    conn = sqlite3.connect(DB_NAME)
    conn.execute('CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, scan_date TEXT, category TEXT, result_text TEXT)')
    conn.commit()
    conn.close()

def save_to_db(cat, txt):
    conn = sqlite3.connect(DB_NAME)
    conn.execute("INSERT INTO history (scan_date, category, result_text) VALUES (?, ?, ?)", (datetime.now().strftime("%d-%m-%Y %I:%M %p"), cat, txt))
    conn.commit()
    conn.close()

def get_history():
    conn = sqlite3.connect(DB_NAME)
    rows = conn.execute("SELECT id, scan_date, category, result_text FROM history ORDER BY id DESC").fetchall()
    conn.close()
    return rows

init_db()

def get_ics(alarm_t):
    dt = datetime.combine(datetime.today(), alarm_t).strftime("%Y%m%dT%H%M%S")
    return f"BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nSUMMARY:Medicine Reminder\nDTSTART:{dt}\nDTEND:{dt}\nEND:VEVENT\nEND:VCALENDAR"

def preprocess(img):
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    den = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    sharp = cv2.filter2D(den, -1, np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]))
    return Image.fromarray(sharp)

def tts_audio(txt, lang):
    buf = io.BytesIO()
    gTTS(text=txt, lang=lang).write_to_fp(buf)
    buf.seek(0)
    return buf

st.title("💊 MediScript AI: Bilingual Medical Prescription Decoder")

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Enter Google Gemini API Key:", type="password")
    st.warning("⚠️ *Disclaimer:* AI-generated for educational/patient understanding only. Consult a doctor before taking medicine.")
    st.subheader("📜 Scan History")
    for r in get_history()[:5]:
        with st.expander(f"Scan #{r[0]} ({r[2]}) - {r[1]}"):
            st.markdown(r[3])

t1, t2, t3 = st.tabs(["🔍 Prescription Decoder", "⏰ Medicine Reminder", "📊 Data Analytics"])

with t1:
    mode = st.radio("Input:", ["📁 Upload Image", "📸 Live Camera"], horizontal=True)
    file = st.file_uploader("Upload Prescription", type=["jpg","jpeg","png"]) if mode == "📁 Upload Image" else st.camera_input("Scan Prescription")
    if file:
        orig = Image.open(file)
        proc = preprocess(orig)
        c1, c2 = st.columns(2)
        c1.image(orig, caption="Original Prescription", use_container_width=True)
        c2.image(proc, caption="OpenCV Enhanced", use_container_width=True)
        if st.button("🚀 Decode Prescription Now", type="primary"):
            if not api_key:
                st.error("Enter Gemini API Key in sidebar!")
            else:
                with st.spinner("Decoding & Translating..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        prompt = (
                            "Analyze this medical prescription. Never use pipe (|) inside cell text or <br> tags. Put each table row on a NEW line. Output strictly in 5 sections:\n\n"
                            "### CAT\nOne category from: Fever/Infection, Dental, Gastric, Pain Relief, Allergy, General.\n\n"
                            "### MEDS\nComma-separated medicine names with timing.\n\n"
                            "### TABLES\n"
                            "#### 🇬🇧 English Prescription Summary\n"
                            "| Medicine Name | Dosage & Timing | Purpose / Use | Confidence & Safety |\n"
                            "| --- | --- | --- | --- |\n\n"
                            "#### 🇮🇳 ગુજરાતીમાં પ્રિસ્ક્રિપ્શનની સમજૂતી\n"
                            "| દવાનું નામ | ડોઝ અને સમય | ઉપયોગ | વિશ્વસનીયતા અને સાવચેતી |\n"
                            "| --- | --- | --- | --- |\n\n"
                            "#### ⚠️ Drug Interaction Alert\n"
                            "Short bulleted alert in English and Gujarati.\n\n"
                            "### ENG_AUD\nShort plain English audio summary.\n\n"
                            "### GUJ_AUD\nShort pure Gujarati script audio summary without English words."
                        )
                        res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=[proc, prompt]).text.replace("<br>", " ")
                        cat = res.split("### CAT")[1].split("### MEDS")[0].strip().splitlines()[0] if "### CAT" in res else "General"
                        meds = [m.strip() for m in res.split("### MEDS")[1].split("### TABLES")[0].split(",") if m.strip()] if "### MEDS" in res else []
                        st.session_state["meds"] = meds
                        tbl = res.split("### TABLES")[1].split("### ENG_AUD")[0].strip() if "### TABLES" in res else res
                        eng_a = res.split("### ENG_AUD")[1].split("### GUJ_AUD")[0].strip() if "### ENG_AUD" in res else "Prescription decoded."
                        guj_a = res.split("### GUJ_AUD")[1].strip() if "### GUJ_AUD" in res else "પ્રિસ્ક્રિપ્શન સ્કેન થઈ ગયું છે."
                        save_to_db(cat, tbl)
                        st.success(f"✅ Decoded! Category: *{cat}*")
                        st.markdown(tbl)
                        st.download_button("📥 Download Report (.txt)", f"Category: {cat}\n\n{tbl}", "MediScript_Report.txt")
                        a1, a2 = st.columns(2)
                        with a1:
                            st.subheader("🔊 Listen in English")
                            st.info(eng_a)
                            st.audio(tts_audio(eng_a, 'en'), format="audio/mp3")
                        with a2:
                            st.subheader("🔊 ગુજરાતીમાં સાંભળો")
                            st.info(guj_a)
                            st.audio(tts_audio(guj_a, 'gu'), format="audio/mp3")
                    except Exception as e:
                        st.error(f"Error: {e}")

with t2:
    st.subheader("⏰ Medicine Reminder & Dose Checkboxes")
    now = datetime.now()
    st.write(f"🕒 *Current Time (અત્યારનો સમય):* {now.strftime('%I:%M %p')}")

    # Custom Alarm Time Selector
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        alarm_time = st.time_input("Set Reminder Time (દવાનો સમય સેટ કરો):", value=now.time())
    with col_t2:
        st.write("")
        st.write("")
        test_alarm = st.button("🔔 Test Voice Alarm Now")

    # Trigger Alarm if current time matches alarm_time or Test button is clicked
    if (now.hour == alarm_time.hour and now.minute == alarm_time.minute) or test_alarm:
        st.error("🚨 *ALARM: દવાનો સમય થઈ ગયો છે! કૃપા કરીને તમારી દવા લો. (Time to take your medicine!)*")
        alarm_msg = "દવાનો સમય થઈ ગયો છે. કૃપા કરીને તમારી દવા સમયસર લો."
        st.audio(tts_audio(alarm_msg, 'gu'), format="audio/mp3", autoplay=True)

    st.divider()
    st.write("### ✅ Daily Dose Checkboxes (આજે લીધેલી દવા પર ટિક કરો):")
    m_list = st.session_state.get("meds", [])
    
    # If no prescription scanned in current session, provide sample checkboxes so user can always test
    if not m_list:
        st.caption("(Tip: Scan a prescription in Tab 1 to load your exact medicines here, or test with sample doses below)")
        m_list = ["Morning Dose (સવારની દવા)", "Afternoon Dose (બપોરની દવા)", "Night Dose (રાતની દવા)"]

    done = sum(st.checkbox(f"💊 {m}", key=f"c_{i}") for i, m in enumerate(m_list))
    st.progress(done / len(m_list))
    st.write(f"*Daily Progress:* {done} / {len(m_list)} doses taken ({int((done/len(m_list))*100)}%)")
    if done == len(m_list):
        st.balloons()
        st.success("🎉 અભિનંદન! તમે આજના બધા જ ડોઝ લઈ લીધા છે!")

    st.divider()
    st.download_button("📲 Download Calendar Alarm (.ics)", get_ics(alarm_time), "Reminder.ics", "text/calendar")

with t3:
    st.subheader("📊 Data Science Analytics")
    recs = get_history()
    if recs:
        df = pd.DataFrame(recs, columns=["ID", "Date", "Category", "Details"])
        c1, c2 = st.columns(2)
        c1.metric("Total Scans", len(df))
        c2.metric("Top Category", df["Category"].mode()[0])
        st.bar_chart(df["Category"].value_counts())
        st.dataframe(df[["ID", "Date", "Category"]], use_container_width=True)
    else:
        st.info("No scans yet.")