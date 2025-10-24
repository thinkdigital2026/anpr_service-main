import json
import logging
import re

import functions_framework
import vertexai
from flask import make_response
from vertexai.generative_models import GenerativeModel, Part, SafetySetting

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define generation configuration
generation_config = {
    "max_output_tokens": 8192,
    "temperature": 0,
    "top_p": 0.95,
}

# Define safety settings
safety_settings = [
    SafetySetting(
        category=SafetySetting.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=SafetySetting.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    ),
    SafetySetting(
        category=SafetySetting.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=SafetySetting.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    ),
    SafetySetting(
        category=SafetySetting.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=SafetySetting.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    ),
    SafetySetting(
        category=SafetySetting.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=SafetySetting.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    ),
]


def generate(image_data):
    try:
        # Initialize Vertex AI project and model
        vertexai.init(project="rare-result-433705-d1", location="us-east1")
        model = GenerativeModel("gemini-1.5-flash-001")

        # print("Vertex AI initialized and model loaded successfully.")

        # Convert image data into the appropriate format
        image_part = Part.from_data(mime_type="image/jpeg", data=image_data)

        # Define the text prompt for the model
        prompt = """
        Analyze the image to detect a vehicle’s number plate, following these criteria:

        1. Do not detect the number plate if the vehicle is unclear in the image.
        2. Ignore number plate detection if the vehicle is visible but captured from a very long distance.
        3. Avoid detection if the number plate is partially visible or unclear.
        4. If the detected license plate has 6 or fewer characters, mark it as an invalid plate and set `number_plate` to "None".

        Only proceed with number plate detection if all conditions are met.  After detecting the number plate, remove any special characters keep only characters and digits.  

        Required output in valid JSON format:

        {
          "number_plate": "<detected_number_plate_or_none>",
          "vehicle_type": "<detected_vehicle_type_or_none>",
          "confidence": <confidence_percentage>,
          "vehicle_direction": "<front_or_back_or_none>"
        }

        Return "None" for fields number_plate, vehicle_type and vehicle_direction where the information cannot be reliably detected and return 0 for confidence field the same. Confidence should be a percentage between 0 and 100 with 2 decimal values, reflecting the accuracy of the detection. The field 'vehicle_direction' should indicate whether the vehicle is facing the front or the back.
        """

        # Generate responses from the model
        # print("Sending request to the model...")
        responses = model.generate_content([image_part, prompt],
                                           generation_config=generation_config,
                                           safety_settings=safety_settings,
                                           stream=True)

        # Accumulate the generated text
        generated_text = ""
        for response in responses:
            generated_text += response.text

        # print("Response received from the model.")

        # Extract JSON data using regex
        json_pattern = r"\{.*?\}"
        match = re.search(json_pattern, generated_text, re.DOTALL)
        if not match:
            print("Failed to extract JSON from the generated text.")
            return {"error": "Failed to extract JSON from the generated text"}

        vehicle_info_json = match.group(0)

        # Convert JSON-like string to a dictionary
        try:
            vehicle_info = json.loads(vehicle_info_json)
            # print("Successfully parsed vehicle information JSON.")
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON: {str(e)}")
            print(f"JSON string: {vehicle_info_json}")
            return {"error": "Failed to parse JSON", "details": str(e)}

        # Handle cases based on confidence score
        confidence_score = vehicle_info.get("confidence", 0)

        if confidence_score is None:
            # print("no confidence level returned")
            return {
                "error": "Low confidence in detection",
                "confidence": 0
            }

        if confidence_score < 50:
            print(f"Low confidence detected: {confidence_score}%")
            return {
                "error": "Low confidence in detection",
                "confidence": confidence_score
            }

        # Handle cases where no number plate or vehicle type is detected
        # if vehicle_info.get("number_plate") == "None" or vehicle_info.get("vehicle_type") == "None":
        #    logger.warning("No valid number plate or vehicle type detected.")
        #    return {
        #        "error": "No valid number plate or vehicle type detected",
        #        "vehicle_info": vehicle_info
        #    }

        # print("Vehicle information extraction successful.")
        return vehicle_info

    except Exception as e:
        print(f"An unexpected error occurred: {str(e)}")
        raise e


@functions_framework.http
def handle_request(request):
    if request.method == "POST":
        # print(f"Request Headers: {request.headers}")
        try:
            user_agent = request.headers.get('User-Agent', 'UA_NOT_FOUND')
            mac_address = request.headers.get('X-Mac-Address', 'MAC_NOT_FOUND')
            platform = request.headers.get('X-Platform', 'PLATFORM_NOT_FOUND')
            hostname = request.headers.get('X-Hostname', 'HOSTNAME_NOT_FOUND')
            print(f"MAC -> {mac_address} UA -> {user_agent} platform -> {platform} hostname -> {hostname}")

            request_stream = request.stream
            image_data = request_stream.read()
            vehicle_info = generate(image_data)

            if vehicle_info.get("error"):
                return make_response(json.dumps(vehicle_info), 200, {"Content-Type": "application/json"})

            return make_response(json.dumps(vehicle_info), 200, {"Content-Type": "application/json"})

        except Exception as e:
            print(f"Failed to process request: {str(e)}")
            return make_response(json.dumps({"error": "Failed to process request", "details": str(e)}), 500,
                                 {"Content-Type": "application/json"})

    else:
        return make_response(json.dumps({"error": "Unsupported HTTP method. Use POST."}), 405,
                             {"Content-Type": "application/json"})