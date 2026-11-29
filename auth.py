from textwrap import dedent
import streamlit as st
import hashlib
import hmac


ITERATIONS = 600_000


def cek_password(password, salt, password_hash):
    hasil = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        ITERATIONS
    ).hex()

    return hmac.compare_digest(hasil, password_hash)



def halaman_login():

    st.markdown(
        dedent("""
        <style>
        /* Background halaman login */
        .stApp {
            background: #F1F6F2 !important;
        }

        [data-testid="stHeader"] {
            background: transparent !important;
        }

        .block-container {
            max-width: 1050px !important;
            padding-top: 3.5rem !important;
            padding-bottom: 2rem !important;
        }

        /* Identitas perusahaan */
        .login-header {
            text-align: center;
            margin-bottom: 2rem;
        }

        .login-logo {
            width: 72px;
            height: 72px;
            margin: 0 auto 16px;
            border-radius: 20px;
            background: #174B38;
            color: #B5E77D;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 38px;
            font-weight: 900;
            box-shadow: 0 8px 20px rgba(23,75,56,.15);
        }

        .login-brand {
            color: #174B38;
            font-size: 32px;
            font-weight: 850;
            letter-spacing: -1px;
        }

        .login-subtitle {
            color: #81958A;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 2px;
            margin-top: 7px;
        }

        /* Judul form */
        .login-welcome {
        color: #174B38;
        font-size: 25px;
        font-weight: 800;
        margin-bottom: 8px;
        text-align: center;
        }

        .login-description {
        color: #81958A;
        font-size: 14px;
        line-height: 1.6;
        margin-bottom: 22px;
        text-align: center;
    }

        /* Kartu login */
        div[data-testid="stForm"] {
            background: #FFFFFF !important;
            border: 1px solid #DFEAE3 !important;
            border-radius: 20px !important;
            padding: 26px !important;
            box-shadow: 0 12px 35px rgba(23,75,56,.07) !important;
        }

        /* Label */
        div[data-testid="stTextInput"] label {
            color: #526B60 !important;
            font-weight: 650 !important;
        }

        /* Input */
        div[data-testid="stTextInput"] input {
            background: #F7FAF8 !important;
            color: #18352D !important;
            border: 1px solid #DCE8E0 !important;
            border-radius: 11px !important;
            min-height: 46px !important;
        }

        div[data-testid="stTextInput"] input:focus {
            border-color: #176B50 !important;
            box-shadow: 0 0 0 1px #176B50 !important;
        }

        /* Tombol masuk */
        div[data-testid="stFormSubmitButton"] button {
            background: #176B50 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 11px !important;
            min-height: 48px !important;
            font-weight: 750 !important;
        }

        div[data-testid="stFormSubmitButton"] button p {
            color: #FFFFFF !important;
        }

        div[data-testid="stFormSubmitButton"] button:hover {
            background: #12563F !important;
        }

        /* Footer */
        .login-footer {
            color: #91A198;
            text-align: center;
            font-size: 12px;
            margin-top: 28px;
        }
        </style>
        """),
        unsafe_allow_html=True,

        )

    # Header identitas perusahaan
    st.markdown(
        '<div class="login-header">'
        '<div class="login-logo">W</div>'
        '<div class="login-brand">TB WARNA PRIMA</div>'
        '<div class="login-subtitle">BUSINESS INTELLIGENCE</div>'
        '</div>',
        unsafe_allow_html=True,
    )


    kiri, tengah, kanan = st.columns([1, 1.5, 1])

    with tengah:

        st.markdown(
            """
            <div class="login-welcome">
                Selamat Datang
            </div>
            <div class="login-description">
                Masuk untuk mengakses sistem informasi
                analisis dan forecasting perusahaan.
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("form_login"):

            username = st.text_input(
                "Username",
                placeholder="Masukkan username",
            )

            password = st.text_input(
                "Password",
                placeholder="Masukkan password",
                type="password",
            )

            masuk = st.form_submit_button(
                "Masuk",
                width="stretch",
            )

        if masuk:
            try:
                akun = st.secrets["auth"]["users"]
                data = akun.get(username)

                if data and cek_password(
                    password,
                    data["salt"],
                    data["password_hash"],
                ):
                    st.session_state["login"] = True
                    st.session_state["username"] = username
                    st.rerun()

                else:
                    st.error(
                        "Username atau password salah."
                    )

            except Exception:
                st.error(
                    "Konfigurasi akun belum tersedia."
                )

    st.markdown(
        """
        <div class="login-footer">
            Sistem Informasi TB Warna Prima · Sukoharjo
        </div>
        """,
        unsafe_allow_html=True,
    )



def wajib_login():
    if not st.session_state.get("login", False):
        halaman_login()
        st.stop()




def tombol_logout():
    with st.sidebar:
        st.markdown(
            """
            <style>
            /* Background tombol logout */
            section[data-testid="stSidebar"]
            div[data-testid="stButton"] button {
                background-color: #EAF3EE !important;
                border: 1px solid #C6DCCF !important;
                border-radius: 12px !important;
                min-height: 44px !important;
            }

            /* Paksa semua elemen tulisan menjadi hijau */
            section[data-testid="stSidebar"]
            div[data-testid="stButton"] button,
            section[data-testid="stSidebar"]
            div[data-testid="stButton"] button * {
                color: #174B38 !important;
                -webkit-text-fill-color: #174B38 !important;
                opacity: 1 !important;
                font-weight: 700 !important;
            }

            /* Saat kursor diarahkan */
            section[data-testid="stSidebar"]
            div[data-testid="stButton"] button:hover,
            section[data-testid="stSidebar"]
            div[data-testid="stButton"] button:hover * {
                background-color: #D9EBDD !important;
                color: #174B38 !important;
                -webkit-text-fill-color: #174B38 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        st.caption(
            f"Login sebagai: {st.session_state.get('username', '')}"
        )

        if st.button(
            "Logout",
            key="logout_sidebar",
            width="stretch",
        ):
            st.session_state.pop("login", None)
            st.session_state.pop("username", None)
            st.rerun()