"""Initial Streamlit entry point for VisionInspect AI."""

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="VisionInspect AI", page_icon="🔎")
    st.title("VisionInspect AI")
    st.write("A visual inspection assistant for manufacturing workflows.")
    st.info(
        "Project skeleton is ready. Image upload and inspection features "
        "will be added in the next stages."
    )


if __name__ == "__main__":
    main()
