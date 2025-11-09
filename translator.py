from deep_translator import GoogleTranslator

def translate_text(text: str, target_language: str) -> str:
    translator = GoogleTranslator(source="auto", target=target_language)
    translated = translator.translate(text)
    return translated