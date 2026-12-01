// Define the Muse class for connecting to the Muse BCI.
let muse;
let socket;
let isConnected = false;

// Define the WebSocket connections for EEG quality and VAD data.
let wsQuality;
let wsVAD;

/**
 * Log output to the console in a fancy way.
 * @param {string} message - The message to log.
 */
function log(message) {
	console.log('%c[MuseConnector]', 'background: #222; color: #bada55; font-weight: bold', message);
}

/**
 * Sleep function for delay.
 * @param {number} ms - The number of milliseconds to sleep.
 * @returns {Promise} - A promise that resolves after the specified delay.
 */
function sleep(ms) {
	return new Promise(resolve => setTimeout(resolve, ms));
}

/**
 * Connect to the WebSocket server.
 */
async function connectWebSocket(endpoint) {
	return new Promise((resolve, reject) => {
		socket = new WebSocket(`/${endpoint}`);

		socket.onopen = () => {
			log(`WebSocket ${endpoint} connection established.`);
			resolve(socket);
		};

		socket.onerror = (error) => {
			log(`WebSocket ${endpoint} error: ${error.message}`);
			reject(error);
		};

		socket.onclose = () => {
			log(`WebSocket ${endpoint} connection closed.`);
		};
	});
}

/**
 * Send data via WebSocket.
 * @param {string} sensor - The sensor name.
 * @param {number} value - The sensor value.
 */
function sendWebSocketData(sensor, value) {

    // Check if the WebSocket is connected
	if (socket && socket.readyState === WebSocket.OPEN) {

        // Create a payload object
		const payload = {
			sensor,
			value,
			timestamp: new Date().toISOString(),
		};

        // Send the payload via WebSocket
		socket.send(JSON.stringify(payload));

	} else {

        // Log
		log("WebSocket is not connected.");

	}
}

/**
 * Connect to the Muse BCI with exponential backoff.
 * @returns {Promise<boolean>} - Returns true if connected successfully, otherwise false.
 */
async function connectMuse() {

    // Log
    log("Attempting to connect to Muse...");

    // Initialize the attempt counter
    let attempts = 0;
    const maxAttempts = 40;

    // Loop until the maximum number of attempts is reached
	while (attempts <= maxAttempts) {

		try {

            // Create a new Muse instance
			muse = new Muse();

            // Connect to the Muse BCI
			await muse.connect();

			// Get the state
			const state = muse.state;
			console.log(state);

            // Check if the connection is successful
			if (state === 2) {

                // Log
				log("Successfully connected to Muse.");

                // Log BCI information
				log(`Battery level: ${muse.batteryLevel}%`);
				log(`Muse Firmware Revision: ${muse.info["fw"]}`);

				// Update the status
				document.getElementById("muse-connection-status").innerText = "MUSE 2 connected successfully!";

				// Hide the connection spinner
				document.querySelector("#connection-page .spinner").style.display = "none";

                // Return true indicating successful connection
                return true;

			} else {
                // If the connection is not successful

                // Log
                console.log("Failed to connect to Muse. Retrying...");

                // Wait for 1 second before retrying
                await sleep(1000);

                // Increment the attempt counter
                attempts++;

                // If the maximum number of attempts is reached, return false
                if (attempts > maxAttempts) {

					// Update the status
					document.getElementById("muse-connection-status").innerText = "Connection failed. Please try again.";

					// Hide the connection spinner
					document.querySelector("#connection-page .spinner").style.display = "none";

					return false;
				}

            }

		} catch (error) {
            // If an error occurs during the connection attempt

            // Log
			log(`Error: ${error.message}`);

            // Wait for 1 second before retrying
			await sleep(1000);

		}
	}
}

/**
 * Start the calibration phase.
 */
async function calibrate(phase) {

	// Go to calibration phases
	switch (phase) {

		// Show the fitting page
		case "fitting":

			// Log
			log("Starting calibration phase...");

			// Show the calibration page
			$("#connection-page").fadeOut(1000, function() {
				$("#calibration-page").fadeIn(1000);
			});

			break;
		
		// Show the EEG quality page
		case "eeg-quality":

			// Log
			log("Starting EEG quality calibration phase...");

			// Show the EEG quality page
			$("#calibration-page").fadeOut(1000, function() {
				$("#eeg-quality-page").fadeIn(1000);
			});

			break;
		
		// Show the recommendation page
		case "completed":

			// Log
			log("Calibration completed.");

			// Stop the EEG quality check
			stopQualityCheck();

			// Start the VAD data transmission
			startVAD();

			// Show the recommendation page
			$("#eeg-quality-page").fadeOut(1000, function() {
				$("#recommendation-page").fadeIn(1000);
			});

			break;
	}

}

async function startQualityCheck(element) {

	// Disable the button and change text
	element.disabled = true;
	element.innerText = "Collecting data...";

	// Show the Go to Recommendation button after 20 seconds
	setTimeout(() => {
		// Fade in the button
		$("#go-to-app").fadeIn(500);
	}, 15 * 1000);

	// Start the transmission loop for EEG quality data
	await startTransmission(wsQuality, true, (event) => {

		// Parse the quality data
		const data = JSON.parse(event.data);

		// Send event to the web page
		const qualityEvent = new CustomEvent("quality", { detail: data });
		document.dispatchEvent(qualityEvent);

	});

}

async function stopQualityCheck() {

	// Disconnect the WebSocket
	wsQuality.close();

}

async function startVAD() {

	// Reset the VAD values
	window.vad = [];

	// Start the transmission loop for VAD data
	await startTransmission(wsVAD, false, (event) => {

		// Parse the VAD data
		const data = JSON.parse(event.data);

		// Push the VAD data to the global array
		window.vad.push(data);

		// Send event to the web page
		const vadEvent = new CustomEvent("vad", { detail: data });
		document.dispatchEvent(vadEvent);

	});

}

/**
 * Start the transmission loop for EEG data.
 */
async function startTransmission(ws, resetOnStart, onMessageCallback) {

	// Prepare the buffer for EEG data:
	//  - 4 channels
	//  - 32 samples
	const samples = 32;
	const channels = 4;
	const buffer = new Array(channels).fill(0).map(() => new Array());

	// Process the result
	ws.onmessage = (event) => onMessageCallback(event);

	// Send the reset buffer command
	if (resetOnStart) {
		ws.send(JSON.stringify({
			action: "reset",
			timestamp: new Date().toISOString(),
		}));
	}

	// Start the transmission loop
	while (ws.readyState === WebSocket.OPEN) {

		// Get EEG data from Muse
		const TP9 = muse.eeg[0].read();
		const AF7 = muse.eeg[1].read();
		const AF8 = muse.eeg[2].read();
		const TP10 = muse.eeg[3].read();

		// Accumulate EEG data in the buffer
		buffer[0].push(TP9);
		buffer[1].push(AF7);
		buffer[2].push(AF8);
		buffer[3].push(TP10);

		// If the buffer is full, send it via WebSocket
		if (buffer[0].length === samples) {

			// Create a payload object
			const payload = {
				action: "eeg",
				data: {
					TP9: buffer[0],
					AF7: buffer[1],
					AF8: buffer[2],
					TP10: buffer[3],
				},
				timestamp: new Date().toISOString(),
			};

			// Send the payload via WebSocket
			ws.send(JSON.stringify(payload));

			// Clear the buffer
			buffer.forEach(channel => channel.length = 0);

		}

		// Wait for the next sample
		await sleep(1);

	}
}


/**
 * Connect to Muse and WebSocket when the page loads.
 */
document.addEventListener("DOMContentLoaded", async () => {

    /* // Connect to the Muse BCI
	const result = await connectMuse();

    // Exit if connection to Muse failed
    if (!result) {
        log("Failed to connect to Muse. Exiting...");
        return;
    }

    // Calibrate the BCI
    await calibrate("fitting");

    // Connect to the WebSocket server
	wsQuality = await connectWebSocket("quality");
    wsVAD = await connectWebSocket("vad"); */
    
});
