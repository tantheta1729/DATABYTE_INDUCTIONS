from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import model  # This imports the club's model.py file

app = FastAPI(title="MNIST Vision Web Integration")

# Allow the frontend to connect without cross-origin errors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Frontend connected via WebSocket!")
    
    try:
        while True:
            # 1. Receive the raw image bytes from the frontend
            image_bytes = await websocket.receive_bytes()
            
            # 2. Pass the bytes directly into the club's predict function
            prediction_result = model.predict(image_bytes)
            
            # 3. Send the resulting JSON dictionary back to the frontend
            await websocket.send_json(prediction_result)
            
    except WebSocketDisconnect:
        print("Frontend disconnected.")
    except Exception as e:
        await websocket.send_json({"error": str(e)})