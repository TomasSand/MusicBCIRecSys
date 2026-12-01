// This function retrieves models from the server and populates the <select> element.
async function fetchModels() {
    // Grab the model dropdown element
    const modelSelect = document.getElementById("modelSelect");

    try {
        // Fetch list of available models from the API
        const response = await fetch('/api/models');
        const models = await response.json();

        // Clear any existing options
        modelSelect.innerHTML = '';

        // For each model, create an <option> element and append to the list
        models.forEach(m => {
            const option = document.createElement('option');
            option.value = m;
            option.text = m;
            modelSelect.appendChild(option);
        });
    } catch (err) {
        // If there's an error, show a fallback option
        modelSelect.innerHTML = '<option>Error loading models</option>';
        console.error(err);
    }
}

// Global variables to track recommendations and their changes
let currentRecommendations = [];
let recommendationListChanged = false;

function arraysEqual(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        if (a[i].id !== b[i].id) return false;
    }
    return true;
}

// This function handles the recommendation request and updates the UI.
async function fetchRecommendations(queryParams) {
    try {
        // Perform a GET request with the query parameters
        const response = await fetch('/api/recommendations?' + queryParams);
        const newRecommendations = await response.json();

        // Check if recommendation list changed
        recommendationListChanged = !arraysEqual(newRecommendations, currentRecommendations);

        // If changed, see if currentPlayingTrackId exists in the new list
        if (recommendationListChanged) {
            const stillExists = newRecommendations.some(track => track.id === currentPlayingTrackId);
            if (!stillExists) {
                currentPlayingTrackId = null;
            }
        }

        // Update our stored recommendations
        currentRecommendations = newRecommendations;

        // Find the recommendations <ul> in the DOM
        const recommendationsList = document.getElementById('recommendations');

        // Clear any previous recommendations
        recommendationsList.innerHTML = '';
        
        // Initialize track feedback with -2 (no feedback yet) for all new recommendations
        const trackFeedback = {};
        newRecommendations.forEach(track => {
            trackFeedback[track.id] = -2;
        });
        sessionStorage.setItem('trackFeedback', JSON.stringify(trackFeedback));

        // Clear track feedback for new recommendations
        sessionStorage.removeItem('trackFeedback');

        // Build the recommendation items
        newRecommendations.forEach((track, index) => {
            // Create a container <li> element
            const trackItem = document.createElement('li');
            trackItem.className = 'track-item';
            trackItem.setAttribute('data-track-id', track.id);

            // Create ranking number element
            const rankingNumber = document.createElement('div');
            rankingNumber.className = 'ranking-number';
            rankingNumber.textContent = index + 1;

            // Create an <img> element for the album cover
            const albumCover = document.createElement('img');
            albumCover.src = track.cover;
            albumCover.alt = 'Cover';
            albumCover.className = 'album-cover';

            // Create a <div> to hold track info
            const trackInfo = document.createElement('div');
            trackInfo.className = 'track-info';

            // Create multiple <span> elements for title, artist, album, duration
            const trackTitle = document.createElement('span');
            trackTitle.className = 'track-title';
            trackTitle.textContent = track.title;

            const trackArtist = document.createElement('span');
            trackArtist.className = 'track-artist';
            trackArtist.textContent = track.artist;

            const trackAlbum = document.createElement('span');
            trackAlbum.className = 'track-album';
            trackAlbum.textContent = track.album;

            const trackDuration = document.createElement('span');
            trackDuration.className = 'track-duration';
            trackDuration.textContent = track.duration;

            // Create audio element if preview is available, otherwise a placeholder
            let previewAudio;
            if (track.preview) {
                previewAudio = document.createElement('audio');
                previewAudio.controls = true;
                previewAudio.className = 'preview-audio';
                const audioSource = document.createElement('source');
                audioSource.src = track.preview;
                audioSource.type = 'audio/mpeg';
                previewAudio.appendChild(audioSource);
            } else {
                previewAudio = document.createElement('span');
                previewAudio.textContent = 'Preview not available';
                previewAudio.className = 'no-preview';
            }

            // Create a button for playing the track through Spotify
            const playButton = document.createElement('button');
            playButton.className = 'play-button';
            playButton.textContent = '';

            // Assign the button's onclick to call playTrack with the track ID
            playButton.onclick = function() {
                playTrack(track.id);
            };

            // Create a small SVG icon for the play button
            const playIcon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
            playIcon.setAttribute('class', 'play-icon');
            playIcon.setAttribute('viewBox', '0 0 24 24');
            playIcon.innerHTML = '<g fill="white"><path d="M8 5v14l11-7z"/></g>';
            playButton.appendChild(playIcon);

            // Create feedback buttons container
            const feedbackContainer = document.createElement('div');
            feedbackContainer.className = 'feedback-buttons';

            // Like button
            const likeButton = document.createElement('button');
            likeButton.className = 'feedback-btn';
            likeButton.textContent = '👍';
            likeButton.title = 'Like';
            likeButton.onclick = function() {
                handleFeedback(track.id, 'like', likeButton, neutralButton, dislikeButton);
            };

            // Neutral button
            const neutralButton = document.createElement('button');
            neutralButton.className = 'feedback-btn';
            neutralButton.textContent = '👌';
            neutralButton.title = 'Neutral';
            neutralButton.onclick = function() {
                handleFeedback(track.id, 'neutral', likeButton, neutralButton, dislikeButton);
            };

            // Dislike button
            const dislikeButton = document.createElement('button');
            dislikeButton.className = 'feedback-btn';
            dislikeButton.textContent = '👎';
            dislikeButton.title = 'Dislike';
            dislikeButton.onclick = function() {
                handleFeedback(track.id, 'dislike', likeButton, neutralButton, dislikeButton);
            };

            feedbackContainer.appendChild(likeButton);
            feedbackContainer.appendChild(neutralButton);
            feedbackContainer.appendChild(dislikeButton);

            // Append spans to the trackInfo container
            trackInfo.appendChild(trackTitle);
            trackInfo.appendChild(trackArtist);
            trackInfo.appendChild(trackAlbum);
            trackInfo.appendChild(trackDuration);

            // Assemble all elements into the trackItem
            trackItem.appendChild(rankingNumber);
            trackItem.appendChild(playButton);
            trackItem.appendChild(albumCover);
            trackItem.appendChild(trackInfo);
            trackItem.appendChild(previewAudio);
            trackItem.appendChild(feedbackContainer);

            // Finally, append trackItem to the recommendations <ul>
            recommendationsList.appendChild(trackItem);
        });

        if (recommendationListChanged && currentPlayingTrackId) {
            // If old track still exists, highlight it
            updateTrackUI(currentPlayingTrackId, false);
        }

        // Automatically play the first track if it's the first recommendation list
        if (currentRecommendations.length > 0 && !currentPlayingTrackId) {
            playTrack(currentRecommendations[0].id);
        }

        // Once recommendations are rendered, re-enable the submit button and remove spinner (if any)
        enableSubmit();
    } catch (err) {
        // Log any fetch errors
        console.error(err);
        enableSubmit();
    }
}

// Helper to re-enable the Submit button and remove spinner
function enableSubmit() {
    const button = document.querySelector('button[type="submit"]');
    const spinnerElem = document.querySelector('.loading-spinner');
    if (spinnerElem) spinnerElem.remove();
    if (button) button.disabled = false;
}

// This function gathers all the form values and initiates a fetch for recommendations.
function fetchRecommendationList(event) {
    // Prevent the form from doing a traditional submit
    if (event) {
        event.preventDefault();
    }

    // Disable the submit button to avoid double-click
    const button = document.querySelector('#recommendation-form button[type="submit"]');
    button.disabled = true;

    // Create and prepend a spinner to show loading
    const spinner = document.createElement('div');
    spinner.className = 'loading-spinner';
    button.prepend(spinner);

    // Get current user from sessionStorage
    const currentUserJson = sessionStorage.getItem('currentUser');
    if (!currentUserJson) {
        alert('No user selected. Please go back to song selection.');
        enableSubmit();
        return;
    }

    const currentUser = JSON.parse(currentUserJson);
    const userId = currentUser.id || currentUser.name; // Use id if available, otherwise use name

    // Get experiment ID from sessionStorage
    const experimentIdJson = sessionStorage.getItem('currentExperimentId');
    if (!experimentIdJson) {
        alert('No experiment found. Please go back to song selection.');
        enableSubmit();
        return;
    }

    const experimentId = JSON.parse(experimentIdJson);

    // Get selected tracks from sessionStorage
    const selectedTracksJson = sessionStorage.getItem('selectedTracks');
    if (!selectedTracksJson) {
        alert('No tracks selected. Please go back to song selection.');
        enableSubmit();
        return;
    }

    const selectedTracks = JSON.parse(selectedTracksJson);

    if (selectedTracks.length === 0) {
        alert('No tracks selected. Please go back to song selection.');
        enableSubmit();
        return;
    }
    
    // Extract item IDs and join them as comma-separated string
    const itemHistory = selectedTracks.map(track => track.id).join(',');

    if (!itemHistory) {
        alert('No valid track IDs found. Please go back to song selection.');
        enableSubmit();
        return;
    }

    // Construct the query parameters
    const params = new URLSearchParams({
        experiment_id: experimentId,
        item_history: itemHistory,
        k: 20  // Number of recommendations to fetch
    });

    // Call the fetch function with the constructed query string
    fetchRecommendations(params.toString());

    // Clear the VAD values if the recommendations are fetched manually
    if (window.vad) {
        window.vad = [];
    }
}

let currentPlayingTrackId = null;

// This function instructs the Spotify IFrame player to load and play a track
function playTrack(trackId) {
    const currentTrackItem = document.querySelector(`.track-item[data-track-id="${trackId}"]`);
    if (currentPlayingTrackId === trackId && currentTrackItem) {
        const playButton = currentTrackItem.querySelector('.play-button');
        // If button is in 'playing' state, pause; otherwise resume
        if (playButton.dataset.state === 'playing') {
            window.EmbedController.pause();
            updateTrackUI(trackId, true);
        } else {
            window.EmbedController.resume();
            updateTrackUI(trackId, false);
        }
    } else {
        window.EmbedController.loadUri(`spotify:track:${trackId}`);
        window.EmbedController.play();
        updateTrackUI(trackId, false);
    }
}

function updateTrackUI(trackId, isPaused) {
    if (currentPlayingTrackId && currentPlayingTrackId !== trackId) {
        const previousTrackItem = document.querySelector(`.track-item[data-track-id="${currentPlayingTrackId}"], .user-track-item[data-spotify-id="${currentPlayingTrackId}"]`);
        if (previousTrackItem) {
            previousTrackItem.classList.remove('playing');
            const prevButton = previousTrackItem.querySelector('.play-button');
            prevButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M8 5v14l11-7z"/></g></svg>';
            prevButton.dataset.state = 'paused';
        }
    }
    const newTrackItem = document.querySelector(`.track-item[data-track-id="${trackId}"]`);
    if (newTrackItem) {
        newTrackItem.classList.add('playing');
        const playButton = newTrackItem.querySelector('.play-button');
        if (isPaused) {
            playButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M8 5v14l11-7z"/></g></svg>';
            playButton.dataset.state = 'paused';
        } else {
            playButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M6 19h4V5H6zm8-14v14h4V5z"/></g></svg>';
            playButton.dataset.state = 'playing';
        }
    }
    currentPlayingTrackId = trackId;
}

// Move to next track if same list, or first track if the list changed
function goToNextTrack() {
    if (!currentRecommendations.length) return;
    if (recommendationListChanged) {
        recommendationListChanged = false;
        const index = currentRecommendations.findIndex(t => t.id === currentPlayingTrackId);
        // If the current playing track is the first in the list and another track is available
        if (index === 0 && currentRecommendations.length > 1) {
            playTrack(currentRecommendations[1].id);
        } else {
            playTrack(currentRecommendations[0].id);
        }
    } else {
        const currentIndex = currentRecommendations.findIndex(t => t.id === currentPlayingTrackId);
        const nextIndex = currentIndex < currentRecommendations.length - 1 ? currentIndex + 1 : 0;
        playTrack(currentRecommendations[nextIndex].id);
    }
}

// Once the Spotify IFrame API is ready, create a controller and store it on the window object
window.onSpotifyIframeApiReady = (IFrameAPI) => {
    const element = document.getElementById('embed-iframe');
    const callback = (EmbedController) => {
        window.EmbedController = EmbedController;

        // Add playback update listener to handle track end and pause/resume events
        window.EmbedController.addListener('playback_update', (state) => {
            if (state.data) {
                // Check if the track has ended
                if (state.data.position >= state.data.duration) {
                    goToNextTrack();
                }
                
                // Check if the track is paused
                if (state.data.isPaused) {
                    // Update the UI to reflect the paused state
                    updateTrackUI(currentPlayingTrackId, true);
                    updateSelectedTrackUI(currentPlayingTrackId, true);
                } else {
                    // Update the UI to reflect the playing state
                    updateTrackUI(currentPlayingTrackId, false);
                    updateSelectedTrackUI(currentPlayingTrackId, false);
                }
            }
        });
    };
    
    // Create the Spotify controller in the specified DOM element
    IFrameAPI.createController(element, {}, callback);
};

// Set up event listeners after the DOM is loaded
window.addEventListener('DOMContentLoaded', function() {
    // Fetch the model list once the page is loaded
    fetchModels();
    // Initialize the recommendation page
    initializeRecommendationPage();
    
    // Add event listener for change selection button
    const changeSelectionBtn = document.getElementById('change-selection-btn');
    if (changeSelectionBtn) {
        changeSelectionBtn.addEventListener('click', function() {
            // Stop the Spotify player if it's playing
            if (window.EmbedController) {
                window.EmbedController.pause();
            }
            
            // Reset current playing track
            currentPlayingTrackId = null;
            
            // Show config button when returning to song selection page
            const configToggleBtn = document.getElementById('config-toggle-btn');
            if (configToggleBtn) {
                configToggleBtn.classList.remove('hidden');
            }
            
            // Hide recommendation page
            const recommendationPage = document.getElementById('recommendation-page');
            const songSelectionPage = document.getElementById('song-selection-page');
            
            if (recommendationPage) recommendationPage.style.display = 'none';
            if (songSelectionPage) songSelectionPage.style.display = '';
        });
    }
    setupRecommendationPageAutoTrigger();
});

// Load user info and selected tracks on recommendation page
function loadRecommendationPageUserInfo() {
    // Clear recommendations list
    const recommendationsList = document.getElementById('recommendations');
    if (recommendationsList) {
        recommendationsList.innerHTML = '';
    }
    
    // Reset recommendation state
    currentRecommendations = [];
    currentPlayingTrackId = null;
    recommendationListChanged = false;
    
    // Load current user from sessionStorage
    const currentUserJson = sessionStorage.getItem('currentUser');
    const selectedTracksJson = sessionStorage.getItem('selectedTracks');
    
    if (currentUserJson) {
        const currentUser = JSON.parse(currentUserJson);
        
        // Display user name
        const userNameDisplay = document.getElementById('display-user-name');
        if (userNameDisplay) {
            userNameDisplay.textContent = currentUser.name || '-';
        }
        const changeSelectionBtn = document.getElementById('change-selection-btn');
        if (changeSelectionBtn) {
            changeSelectionBtn.textContent = 'Change User / Selections';
        }
    }
    
    if (selectedTracksJson) {
        const selectedTracks = JSON.parse(selectedTracksJson);
        
        // Display selected tracks
        const tracksListContainer = document.getElementById('user-selected-tracks-list');
        if (tracksListContainer) {
            tracksListContainer.innerHTML = '';
            
            if (selectedTracks.length === 0) {
                tracksListContainer.innerHTML = '<p style="text-align: center; color: #888; padding: 20px;">No tracks selected</p>';
            } else {

                // Get Spotify IDs for selected tracks and cache them
                const trackIds = selectedTracks.map(t => t.id);
                
                fetch('/api/tracks/spotify-ids', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ids: trackIds })
                })
                .then(response => response.json())
                .then(spotifyIds => {
                    // Cache the Spotify IDs in sessionStorage
                    sessionStorage.setItem('spotifyIds', JSON.stringify(spotifyIds));
                    renderSelectedTracksWithSpotifyIds(selectedTracks, spotifyIds);
                })
                .catch(error => {
                    console.error('Error fetching Spotify IDs:', error);
                    // Fallback: display tracks without play buttons
                    renderSelectedTracksWithoutSpotifyIds(selectedTracks);
                });

                // Check if Spotify IDs are already cached in sessionStorage
                // let cachedSpotifyIds = sessionStorage.getItem('spotifyIds');
                // if (cachedSpotifyIds) {
                //     cachedSpotifyIds = JSON.parse(cachedSpotifyIds);
                //     renderSelectedTracksWithSpotifyIds(selectedTracks, cachedSpotifyIds);
                // } else {
                //     // Get Spotify IDs for selected tracks and cache them
                //     const trackIds = selectedTracks.map(t => t.id);
                    
                //     fetch('/api/tracks/spotify-ids', {
                //         method: 'POST',
                //         headers: { 'Content-Type': 'application/json' },
                //         body: JSON.stringify({ ids: trackIds })
                //     })
                //     .then(response => response.json())
                //     .then(spotifyIds => {
                //         // Cache the Spotify IDs in sessionStorage
                //         sessionStorage.setItem('spotifyIds', JSON.stringify(spotifyIds));
                //         renderSelectedTracksWithSpotifyIds(selectedTracks, spotifyIds);
                //     })
                //     .catch(error => {
                //         console.error('Error fetching Spotify IDs:', error);
                //         // Fallback: display tracks without play buttons
                //         renderSelectedTracksWithoutSpotifyIds(selectedTracks);
                //     });
                // }
            }
        }
    }
}

// Helper function to render selected tracks with Spotify IDs
function renderSelectedTracksWithSpotifyIds(selectedTracks, spotifyIds) {
    const tracksListContainer = document.getElementById('user-selected-tracks-list');
    selectedTracks.forEach(track => {
        const spotifyData = spotifyIds.find(s => s.db_track_id == track.id);
        const spotifyId = spotifyData ? spotifyData.spotify_id : null;
        
        const trackItem = document.createElement('div');
        trackItem.className = 'user-track-item';
        if (spotifyId) {
            trackItem.setAttribute('data-spotify-id', spotifyId);
        }
        
        // Add play button if Spotify ID is available
        const playButton = document.createElement('button');
        if (spotifyId) {
            playButton.className = 'play-button';
            playButton.onclick = function() {
                playSelectedTrack(spotifyId);
            };
        } else {
            playButton.className = 'play-button disabled';
        }
        playButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M8 5v14l11-7z"/></g></svg>';
        trackItem.appendChild(playButton);

        const trackInfo = document.createElement('div');
        trackInfo.className = 'user-track-info';
        
        const trackTitle = document.createElement('span');
        trackTitle.className = 'user-track-title';
        trackTitle.textContent = track.title;
        
        const trackArtist = document.createElement('span');
        trackArtist.className = 'user-track-artist';
        trackArtist.textContent = track.artist;
        
        trackInfo.appendChild(trackTitle);
        trackInfo.appendChild(trackArtist);
        trackItem.appendChild(trackInfo);
        
        tracksListContainer.appendChild(trackItem);
    });
}

// Helper function to render selected tracks without Spotify IDs (fallback)
function renderSelectedTracksWithoutSpotifyIds(selectedTracks) {
    const tracksListContainer = document.getElementById('user-selected-tracks-list');
    selectedTracks.forEach(track => {
        const trackItem = document.createElement('div');
        trackItem.className = 'user-track-item';

        const playButton = document.createElement('button');
        playButton.className = 'play-button disabled';
        playButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M8 5v14l11-7z"/></g></svg>';
        trackItem.appendChild(playButton);

        const trackInfo = document.createElement('div');
        trackInfo.className = 'user-track-info';
        
        const trackTitle = document.createElement('span');
        trackTitle.className = 'user-track-title';
        trackTitle.textContent = track.title;
        
        const trackArtist = document.createElement('span');
        trackArtist.className = 'user-track-artist';
        trackArtist.textContent = track.artist;
        
        trackInfo.appendChild(trackTitle);
        trackInfo.appendChild(trackArtist);
        trackItem.appendChild(trackInfo);
        
        tracksListContainer.appendChild(trackItem);
    });
}

/**
 * Initialize recommendation page with user info
 */
function initializeRecommendationPage() {
    // Load user info and selected tracks
    loadRecommendationPageUserInfo();
    
    // Load current user from sessionStorage
    const currentUserJson = sessionStorage.getItem('currentUser');
    const selectedTracksJson = sessionStorage.getItem('selectedTracks');
    const submitButton = document.querySelector('#recommendation-form button[type="submit"]');
    
    if (submitButton) {
        // Button should only be enabled if both user and tracks exist
        if (currentUserJson && selectedTracksJson) {
            try {
                const currentUser = JSON.parse(currentUserJson);
                const selectedTracks = JSON.parse(selectedTracksJson);
                
                if (currentUser && currentUser.name && Array.isArray(selectedTracks) && selectedTracks.length > 0) {
                    submitButton.disabled = false;
                    submitButton.classList.remove('disabled-button');
                } else {
                    submitButton.disabled = true;
                    submitButton.classList.add('disabled-button');
                }
            } catch (error) {
                console.error('Error parsing user or tracks data:', error);
                submitButton.disabled = true;
                submitButton.classList.add('disabled-button');
            }
        } else {
            submitButton.disabled = true;
            submitButton.classList.add('disabled-button');
        }
    }
}

let autoTriggerExecuted = false;

function triggerRecommendationButton() {
    if (autoTriggerExecuted) {
        console.log('Auto-trigger already executed, skipping');
        return;
    }
    
    const submitButton = document.querySelector('#recommendation-form button[type="submit"]');
    if (submitButton && !submitButton.disabled) {
        console.log('Auto-triggering recommendation button');
        autoTriggerExecuted = true;
        submitButton.click();
    } else {
        console.log('Submit button not ready or disabled');
    }
}

function setupRecommendationPageAutoTrigger() {
    const recommendationPage = document.getElementById('recommendation-page');
    if (!recommendationPage) return;

    let hasTriggered = false;

    const tryTrigger = () => {
        const isVisible = window.getComputedStyle(recommendationPage).display !== 'none';
        const submitButton = document.querySelector('#recommendation-form button[type="submit"]');
        
        if (isVisible && !hasTriggered && submitButton && !submitButton.disabled && !autoTriggerExecuted) {
            hasTriggered = true;
            console.log('Page became visible, triggering recommendations');
            triggerRecommendationButton();
        }
    };

    // Observer for style changes
    new MutationObserver(tryTrigger).observe(recommendationPage, {
        attributes: true,
        attributeFilter: ['style', 'class']
    });

    // Initial check
    tryTrigger();
}

// Set up event listeners for EEG quality values
document.addEventListener('quality', function(event) {

    // Update the EEG quality values in the UI
    const qualityValue = event.detail;
    
    // Update the EEG quality values in the UI
    document.getElementById('eeg-quality-status').innerText = qualityValue.quality + (qualityValue.badChannels ? ` (${qualityValue.badChannels.join(', ')})` : '')

});

// Set up event listeners for new VAD values
let autoFetchInterval = null;
document.addEventListener('vad', function(event) {

    // Check if current user exists
    const currentUserJson = sessionStorage.getItem('currentUser');
    if (!currentUserJson) {
        return;
    }

    // Set the update interval for the recommendations
    const updateIntervalSeconds = 60;

    // Update the VAD values in the UI
    const vadValues = event.detail;
    document.getElementById('valence').value = vadValues.v;
    document.getElementById('arousal').value = vadValues.a;
    document.getElementById('dominance').value = vadValues.d;

    // If the auto-fetch interval is not set, create it and fetch recommendations every updateIntervalSeconds
    if (!autoFetchInterval) {

        // Fetch recommendations immediately
        fetchRecommendationList();

        // Set the interval to fetch recommendations
        autoFetchInterval = setInterval(() => {
            fetchRecommendationList();
            window.vad = [];
        }, updateIntervalSeconds * 1000);
        
    }

});

/**
 * Toggles the submit button based on user selection.
 * @deprecated This function is no longer needed as we removed the user dropdown
 */
function toggleSubmitButton() {
    // This function is kept for backwards compatibility but does nothing
    // User validation is now handled in initializeRecommendationPage()
    console.warn('toggleSubmitButton is deprecated and will be removed in future versions');
}

// Store timeout IDs for each track's feedback buttons
const feedbackTimeouts = {};

/**
 * Handle feedback button clicks
 */
async function handleFeedback(trackId, feedbackType, likeBtn, neutralBtn, dislikeBtn) {
    likeBtn.classList.remove('active-like');
    neutralBtn.classList.remove('active-neutral');
    dislikeBtn.classList.remove('active-dislike');

    if (feedbackType === 'like') {
        likeBtn.classList.add('active-like');
    } else if (feedbackType === 'neutral') {
        neutralBtn.classList.add('active-neutral');
    } else if (feedbackType === 'dislike') {
        dislikeBtn.classList.add('active-dislike');
    }

    const feedback = {
        trackId: trackId,
        type: feedbackType,
        timestamp: new Date().toISOString()
    };

    // Map feedback type to numeric value: -1 (dislike), 0 (neutral), 1 (like)
    const feedbackValue = feedbackType === 'like' ? 1 : feedbackType === 'neutral' ? 0 : -1;

    // Save feedback to database
    const experimentIdJson = sessionStorage.getItem('currentExperimentId');
    if (experimentIdJson) {
        const experimentId = JSON.parse(experimentIdJson);
        
        // Get current feedbacks object
        const trackFeedback = JSON.parse(sessionStorage.getItem('trackFeedback') || '{}');
        trackFeedback[trackId] = feedbackValue;
        sessionStorage.setItem('trackFeedback', JSON.stringify(trackFeedback));
        
        // Build feedbacks array from current recommendations, use -2 for no feedback
        const feedbacks = currentRecommendations.map(rec => {
            return trackFeedback[rec.id] !== undefined && trackFeedback[rec.id] !== -2 
                ? trackFeedback[rec.id] 
                : -2;
        });
        
        try {
            await fetch(`/api/experiments/${experimentId}/feedbacks`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ feedbacks: feedbacks })
            });
        } catch (error) {
            console.error('Error saving feedback:', error);
        }
    }

    console.log('Feedback recorded:', feedback);

    if (feedbackTimeouts[trackId]) {
        clearTimeout(feedbackTimeouts[trackId]);
    }

    const feedbackContainer = likeBtn.parentElement;
    feedbackContainer.classList.remove('hidden');

    feedbackTimeouts[trackId] = setTimeout(() => {
        feedbackContainer.classList.add('hidden');
    }, 2000);
}

/**
 * Play a selected track from the user's selection list
 */
function playSelectedTrack(trackId) {
    const currentTrackItem = document.querySelector(`.user-track-item[data-spotify-id="${trackId}"]`);
    if (currentPlayingTrackId === trackId && currentTrackItem) {
        const playButton = currentTrackItem.querySelector('.play-button');
        // If button is in 'playing' state, pause; otherwise resume
        if (playButton.dataset.state === 'playing') {
            window.EmbedController.pause();
            updateSelectedTrackUI(trackId, true);
        } else {
            window.EmbedController.resume();
            updateSelectedTrackUI(trackId, false);
        }
    } else {
        window.EmbedController.loadUri(`spotify:track:${trackId}`);
        window.EmbedController.play();
        updateSelectedTrackUI(trackId, false);
    }

    // Use the existing playTrack function but update UI differently
    // if (window.EmbedController) {
    //     window.EmbedController.loadUri(`spotify:track:${trackId}`);
    //     window.EmbedController.play();
    //     updateSelectedTrackUI(trackId);
    // }
}

/**
 * Update UI for selected tracks playback
 */
function updateSelectedTrackUI(trackId, isPaused) {
    if (currentPlayingTrackId && currentPlayingTrackId !== trackId) {
        const previousTrackItem = document.querySelector(`.user-track-item[data-spotify-id="${currentPlayingTrackId}"], .track-item[data-track-id="${currentPlayingTrackId}"]`);
        if (previousTrackItem) {
            previousTrackItem.classList.remove('playing');
            const prevButton = previousTrackItem.querySelector('.play-button');
            prevButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M8 5v14l11-7z"/></g></svg>';
            prevButton.dataset.state = 'paused';
        }
    }
    const newTrackItem = document.querySelector(`.user-track-item[data-spotify-id="${trackId}"]`);
    if (newTrackItem) {
        newTrackItem.classList.add('playing');
        const playButton = newTrackItem.querySelector('.play-button');
        if (isPaused) {
            playButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M8 5v14l11-7z"/></g></svg>';
            playButton.dataset.state = 'paused';
        } else {
            playButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M6 19h4V5H6zm8-14v14h4V5z"/></g></svg>';
            playButton.dataset.state = 'playing';
        }
    }
    currentPlayingTrackId = trackId;
    
    // Remove active state from all selected track buttons
    // const allSelectedButtons = document.querySelectorAll('.user-track-item .play-button');
    // allSelectedButtons.forEach(btn => {
    //     btn.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M8 5v14l11-7z"/></g></svg>';
    //     btn.classList.remove('playing');
    // });
    
    // // Set active state for current track
    // const currentButton = document.querySelector(`.user-track-item[data-spotify-id="${trackId}"] .play-button`);
    // if (currentButton) {
    //     currentButton.innerHTML = '<svg class="play-icon" viewBox="0 0 24 24"><g fill="white"><path d="M6 19h4V5H6zm8-14v14h4V5z"/></g></svg>';
    //     currentButton.classList.add('playing');
    // }
}
