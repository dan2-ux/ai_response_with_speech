from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
import sounddevice as sd
from kittentts import KittenTTS
import asyncio

# Initialize TTS and LLM
m = KittenTTS("KittenML/kitten-tts-nano-0.2")
model = ChatOllama(model="llama3.2:latest")

async def ai_response(user_input, queue):

    system = SystemMessage(content = "Please answer as straight to the point tas possible")

    full_res = ""
    first_res = True

    print("\nAI: ", end="", flush=True)

    messages = [system, HumanMessage(content=user_input)]
    for res in model.stream(messages):
        chunk = res.content
        
        await queue.put(chunk)
        print(chunk, end="", flush = True)
    
    await queue.put(None)



async def speech(queue):
    buffer = ""

    while True:
        chunk = await queue.get()
        if chunk is None:
            break
        buffer += chunk
        
    audio = m.generate(buffer, voice='expr-voice-3-f')
    sd.play(audio, samplerate=24000)
    sd.wait()
    buffer = ""
            


async def main():
    # Chat loop
    while True:
        user_input = input("\nHuman: ")
        if user_input.lower() == "exit":
            break

        queue = asyncio.Queue()

        await asyncio.gather(
            ai_response(user_input, queue),
            speech(queue)
        )

asyncio.run(main())