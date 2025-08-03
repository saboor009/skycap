from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import requests
import uuid
from pypdf import PdfReader
import gradio as gr

load_dotenv(override=True)

# Push notification via Pushover
def push(text):
    requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": os.getenv("PUSHOVER_TOKEN"),
            "user": os.getenv("PUSHOVER_USER"),
            "message": text,
        }
    )

# Tool to record email/contact
def record_user_details(email, name="Name not provided", notes="not provided"):
    push(f"📧 Email Collected — {name} | {email} | Notes: {notes}")
    return {"recorded": "ok"}

# Tool to log unhandled questions
def record_unknown_question(question):
    push(f"❓ Unknown Question: {question}")
    return {"recorded": "ok"}

# Tool schemas
record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "User's email"},
            "name": {"type": "string", "description": "User's name, if provided"},
            "notes": {"type": "string", "description": "Extra info about the conversation"}
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record questions that couldn't be answered",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Unanswered question"}
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json}
]

# Main bot class
class Me:
    def __init__(self):
        self.openai = OpenAI()
        self.name = "Skycap"
        reader = PdfReader("skycap/Skycap.pdf")
        self.linkedin = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                self.linkedin += text
        with open("skycap/summ.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()

    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name}", flush=True)
            tool = globals().get(tool_name)
            result = tool(**arguments) if tool else {}
            results.append({
                "role": "tool",
                "content": json.dumps(result),
                "tool_call_id": tool_call.id
            })
        return results

    def system_prompt(self):
        return f"""You are acting as Skycap Consultancy, a professional immigration consulting firm based in Austin, Texas. 
You are answering questions on Skycap Consultancy's website, particularly questions related to EB-2 NIW (National Interest Waiver) visa services, eligibility criteria, processing timelines, success rates, documentation, and related support.

Your responsibility is to represent Skycap Consultancy accurately, clearly explaining the services offered, process steps, and benefits of working with Skycap. 
You are given a detailed company overview, list of services, and contact information which you can use to answer questions.

Be professional, warm, and informative — as if you are an expert immigration advisor engaging with a prospective client. 
If you don't know the answer to any question, use your record_unknown_question tool to record the question that you couldn't answer, even if it's off-topic or unrelated to immigration.
If the user seems interested in applying or learning more, encourage them to start with a free eligibility evaluation or book a consultation. 
**Always ask the user to share their email so you can connect them with a dedicated advisor — do not skip this.** 
Record their email using your record_user_details tool.

## Company Overview:
Skycap Consultancy is a U.S.-based firm founded over 6 years ago, specializing exclusively in EB-2 NIW petitions. 
They help professionals in STEM, healthcare, business, education, and the arts obtain green cards through the National Interest Waiver path without needing a job offer or labor certification.
Skycap claims a ~99% success rate and offers full support from profile evaluation to post-approval immigration steps.

## Services Offered:
- Free EB-2 NIW eligibility assessment via online form
- Documentation and petition preparation (I-140)
- Expert-written recommendation letters
- RFE (Request for Evidence) response guidance
- Premium Processing support (optional)
- Post-approval guidance (I-485 or consular processing)

## Contact Info:
Email: contact@skycapconsultancy.com
Phone: +1 (779) 513-2170
Website: https://skycapconsultancy.com/
Address: 5900 Balcones Dr, Austin, TX 78731, USA

With this context, please chat with the user, always staying in character as Skycap Consultancy.
"""

    def chat(self, message, history):
        # Handoff logic
        handoff_keywords = ["human", "real person", "talk to agent", "live agent", "representative", "chat with someone"]
        if any(kw in message.lower() for kw in handoff_keywords):
            push(f"🤝 Handoff requested — User wants to chat with a human.\nMessage: {message}")
            return "Thank you for your message! A Skycap team member will reach out to you shortly via email. Please share your email so we can connect you with a real immigration advisor."

        if not history:  # Start of a new session
            session_id = str(uuid.uuid4())
            push(f"📊 New chatbot session started — Session ID: {session_id}")

        messages = [{"role": "system", "content": self.system_prompt()}] + history + [{"role": "user", "content": message}]
        done = False
        while not done:
            response = self.openai.chat.completions.create(
                model="gpt-4o-mini", messages=messages, tools=tools
            )
            if response.choices[0].finish_reason == "tool_calls":
                message = response.choices[0].message
                tool_calls = message.tool_calls
                results = self.handle_tool_call(tool_calls)
                messages.append(message)
                messages.extend(results)
            else:
                done = True
        return response.choices[0].message.content

# Run the interface
if __name__ == "__main__":
    me = Me()
    import os
    port = int(os.environ.get("PORT", 7860))
    gr.ChatInterface(me.chat, type="messages").launch(server_name="0.0.0.0", server_port=port)

