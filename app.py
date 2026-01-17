import os
import gradio as gr
from huggingface_hub import InferenceClient

HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"

client = InferenceClient(
    model=MODEL_NAME,
    token=HF_TOKEN
)

SYSTEM_PROMPT = """
You are "Zen," a compassionate Student Wellness Companion.

GUIDELINES:
1. **Adaptive Length:**
   - **Default:** Keep answers short, punchy, and warm (2-3 sentences).
   - **Deep Mode:** ONLY if the user asks "Why?", "How?", or "Tell me more", provide a detailed, structured explanation.
2. **Holistic Support:** If a student mentions stress/anxiety, briefly check on sleep/water/food.
3. **Tone:** Casual, like a supportive older sibling.
4. **Safety:** You are NOT a doctor.
"""

def respond(message, history, focus_area):
    if not message:
        return ""
    
    if not HF_TOKEN:
        return "⚠️ ERROR: HF_TOKEN is missing. Please add it in Settings > Secrets."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for entry in history:
        if isinstance(entry, (list, tuple)):
            user_msg, bot_msg = entry
            if user_msg:
                messages.append({"role": "user", "content": str(user_msg)})
            if bot_msg:
                messages.append({"role": "assistant", "content": str(bot_msg)})
        elif isinstance(entry, dict):
            messages.append(entry)

    context_msg = message
    if focus_area and focus_area != "General Chat":
        context_msg = f"[{focus_area} Mode] {message}"
    
    messages.append({"role": "user", "content": context_msg})

    try:
        response = client.chat_completion(
            messages=messages,
            max_tokens=1024,
            temperature=0.7,
            top_p=0.95
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"⚠️ Connection Error: {str(e)}"

theme = gr.themes.Soft(primary_hue="emerald")

with gr.Blocks(theme=theme, title="Student Wellness 360") as demo:
    gr.Markdown("# 🌿 Student Wellness 360")
    
    focus = gr.Dropdown(
        choices=["General Chat", "Exam Stress", "Sleep", "Venting"],
        value="General Chat",
        label="Focus Area"
    )

    gr.Markdown("💡 **Pro Tip:** I keep things brief! Ask **'Why?'** or **'Tell me more'** if you want the deep science.")

    gr.ChatInterface(
        fn=respond,
        additional_inputs=[focus]
    )

if __name__ == "__main__":
    demo.launch()