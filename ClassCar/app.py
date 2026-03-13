import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(
    page_title="Классификатор автомобилей",
    page_icon="🚗",
    initial_sidebar_state="expanded",
    layout="centered",
)

@st.cache_resource
def load_model():
    pipe = pipeline(
        "image-classification",
        model="abdusah/CarViT",
    )
    return pipe

def main():
    st.markdown(
        """
        <h1 style='text-align: center; color: white;'>
             Классификатор автомобилей
        </h1>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader("Загрузка изображения")
    uploaded_file = st.file_uploader(
        "Выберите изображение автомобиля (JPG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, use_container_width=True)

    st.divider()

    if uploaded_file is not None:
        pipe = load_model()
        result = pipe(image, top_k=1)[0]
        st.markdown(f"""
            <h1 style='text-align: center; color: white;'>
                Результат
                <br>
                Марка автомобиля: {result['label']}
                <br>
                Уверенность: {result['score']*100:.1f}%
            </h1>
            """,
            unsafe_allow_html=  True,
        )


if __name__ == "__main__":
    main()
