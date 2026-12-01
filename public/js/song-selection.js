// State management
const songSelectionState = {
    selectedTracks: [],
    searchResults: [],
    maxSelections: 10,
    searchTimeout: null,
    currentUser: null,
    isUserConfirmed: false,
    currentExperimentId: null,
    selectedModel: null,
    isConfigConfirmed: false,
    isConfigPanelVisible: false
};

// Generate a random 20-character ID
function generateRandomId() {
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
    let result = '';
    for (let i = 0; i < 20; i++) {
        result += chars.charAt(Math.floor(Math.random() * chars.length));
    }
    return result;
}

// Initialize the song selection page
async function initializeSongSelection() {
    const searchInput = document.getElementById('song-search-input');
    const clearButton = document.getElementById('clear-search');
    const continueButton = document.getElementById('continue-to-recommendations');
    const confirmUserBtn = document.getElementById('confirm-user-btn');
    const changeUserBtn = document.getElementById('change-user-btn');
    const removeUserBtn = document.getElementById('remove-user-btn');
    const renameUserBtn = document.getElementById('rename-user-btn');
    const clearTracksBtn = document.getElementById('clear-tracks-btn');
    const exportBtn = document.getElementById('export-btn');
    const importBtn = document.getElementById('import-btn');
    const importFileInput = document.getElementById('import-file-input');
    const confirmConfigBtn = document.getElementById('confirm-config-btn');
    const changeConfigBtn = document.getElementById('change-config-btn');
    const configToggleBtn = document.getElementById('config-toggle-btn');

    // Load models into config dropdown
    await loadModelsForConfig();

    // Load users from database and populate datalist
    await populateUserDatalist();

    // Search input event listener with debouncing
    searchInput.addEventListener('input', handleSearch);

    // Clear search button event listener
    clearButton.addEventListener('click', clearSearch);

    // Continue button event listener
    continueButton.addEventListener('click', proceedToRecommendations);

    // Configuration toggle button event listener
    configToggleBtn.addEventListener('click', toggleConfigPanel);

    // Configuration event listeners
    confirmConfigBtn.addEventListener('click', confirmConfiguration);
    changeConfigBtn.addEventListener('click', changeConfiguration);

    // User management event listeners
    confirmUserBtn.addEventListener('click', confirmUser);
    changeUserBtn.addEventListener('click', changeUser);
    removeUserBtn.addEventListener('click', removeUser);
    renameUserBtn.addEventListener('click', renameUser);
    clearTracksBtn.addEventListener('click', clearTracks);

    // Import/Export event listeners
    exportBtn.addEventListener('click', exportUserTracks);
    importBtn.addEventListener('click', () => importFileInput.click());
    importFileInput.addEventListener('change', importUserTracks);

    // Set default model if not configured
    if (!songSelectionState.isConfigConfirmed) {
        const modelSelect = document.getElementById('model-select-config');
        if (modelSelect.options.length > 0) {
            songSelectionState.selectedModel = modelSelect.value;
            songSelectionState.isConfigConfirmed = true;
            sessionStorage.setItem('selectedModel', modelSelect.value);
        }
    }

    // Initial render
    renderSearchResults();
    renderSelectedTracks();
    updateUIState();
}

// Load models for configuration
async function loadModelsForConfig() {
    const modelSelect = document.getElementById('model-select-config');
    
    try {
        const response = await fetch('/api/models');
        const models = await response.json();
        
        modelSelect.innerHTML = '';
        
        models.forEach(m => {
            const option = document.createElement('option');
            option.value = m;
            option.text = m;
            modelSelect.appendChild(option);
        });
        
        console.log(`Loaded ${models.length} models for configuration`);
    } catch (error) {
        console.error('Error loading models:', error);
        modelSelect.innerHTML = '<option>Error loading models</option>';
    }
}

// Confirm experiment configuration
function confirmConfiguration() {
    const modelSelect = document.getElementById('model-select-config');
    const selectedModel = modelSelect.value;
    
    if (!selectedModel) {
        alert('Please select a model');
        return;
    }
    
    songSelectionState.selectedModel = selectedModel;
    songSelectionState.isConfigConfirmed = true;
    
    // Store in sessionStorage
    sessionStorage.setItem('selectedModel', selectedModel);
    
    updateUIState();
}

// Change experiment configuration
function changeConfiguration() {
    songSelectionState.selectedModel = null;
    songSelectionState.isConfigConfirmed = false;
    sessionStorage.removeItem('selectedModel');
    
    updateUIState();
}

// Populate user datalist from database
async function populateUserDatalist() {
    const datalist = document.getElementById('user-suggestions');
    datalist.innerHTML = '';

    try {
        const response = await fetch('/api/users');
        const users = await response.json();

        users.sort((a, b) => a.name.localeCompare(b.name));

        users.forEach(user => {
            const option = document.createElement('option');
            option.value = user.name;
            datalist.appendChild(option);
        });

        console.log(`Loaded ${users.length} users from database`);
    } catch (error) {
        console.error('Error loading users:', error);
    }
}

// Find user data by name
async function findUserByName(userName) {
    try {
        const response = await fetch('/api/users');
        const users = await response.json();
        
        const normalizedName = userName.toLowerCase().trim();
        const user = users.find(u => u.name.toLowerCase().trim() === normalizedName);
        
        return user || null;
    } catch (error) {
        console.error('Error finding user:', error);
        return null;
    }
}

// Confirm user selection
async function confirmUser() {
    const userInput = document.getElementById('user-input');
    const userName = userInput.value.trim();

    if (!userName) {
        alert('Please enter a user name');
        return;
    }

    // Check if user exists in database
    const existingUser = await findUserByName(userName);

    if (existingUser) {
        // Existing user - load their history
        songSelectionState.currentUser = { 
            name: existingUser.name, 
            id: existingUser.id,
            isNew: false 
        };
        
        // Load user history directly
        try {
            const response = await fetch(`/api/users/${existingUser.id}/history`);
            if (response.ok) {
                const historyData = await response.json();
                const trackIds = historyData.track_ids || [];
                
                if (trackIds.length > 0) {
                    const batchResponse = await fetch('/api/tracks/batch', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ ids: trackIds })
                    });
                    
                    if (batchResponse.ok) {
                        const results = await batchResponse.json();
                        songSelectionState.selectedTracks = results.map(track => ({
                            id: track.id,
                            title: track.track_name,
                            artist: track.artist_name
                        }));
                    } else {
                        songSelectionState.selectedTracks = [];
                    }
                } else {
                    songSelectionState.selectedTracks = [];
                }
            } else {
                songSelectionState.selectedTracks = [];
            }
        } catch (error) {
            console.error('Error loading user history:', error);
            songSelectionState.selectedTracks = [];
        }
    } else {
        // New user - create user
        const newUserId = generateRandomId();
        try {
            const response = await fetch('/api/users', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id: newUserId, name: userName })
            });
            
            if (!response.ok) {
                alert('Failed to create user');
                return;
            }
            
            songSelectionState.currentUser = { 
                name: userName, 
                id: newUserId,
                isNew: true 
            };
            songSelectionState.selectedTracks = [];
        } catch (error) {
            console.error('Error creating user:', error);
            alert('Failed to create user');
            return;
        }
    }

    songSelectionState.isUserConfirmed = true;
    updateUIState();
    renderSelectedTracks();
    updateProgress();
}

// Change user
async function changeUser() {
    songSelectionState.currentUser = null;
    songSelectionState.isUserConfirmed = false;
    songSelectionState.selectedTracks = [];
    songSelectionState.searchResults = [];
    songSelectionState.currentExperimentId = null;

    const userInput = document.getElementById('user-input');
    userInput.value = '';

    updateUIState();
    renderSearchResults();
    renderSelectedTracks();
    updateProgress();
}

// Load user tracks (now uses new data structure)
async function loadUserTracks(userName) {
    const result = loadUserDataByName(userName);
    if (result) {
        songSelectionState.selectedTracks = result.userData.tracks || [];
        renderSelectedTracks();
        updateProgress();
    }
}

// Toggle configuration panel visibility
function toggleConfigPanel() {
    songSelectionState.isConfigPanelVisible = !songSelectionState.isConfigPanelVisible;
    const configSection = document.querySelector('.experiment-config-section');
    const configToggleBtn = document.getElementById('config-toggle-btn');
    
    if (songSelectionState.isConfigPanelVisible) {
        configSection.style.display = 'block';
        configToggleBtn.classList.add('active');
    } else {
        configSection.style.display = 'none';
        configToggleBtn.classList.remove('active');
    }
}

// Update UI state based on user confirmation
function updateUIState() {
    const experimentConfigSection = document.querySelector('.experiment-config-section');
    const configInputContainer = document.querySelector('.config-input-container');
    const configStatus = document.getElementById('config-status');
    const configStatusText = document.getElementById('config-status-text');
    const userSelectionSection = document.querySelector('.user-selection-section');
    const userInputContainer = document.querySelector('.user-input-container');
    const userStatus = document.getElementById('user-status');
    const userStatusText = document.getElementById('user-status-text');
    const progressIndicator = document.querySelector('.progress-indicator');
    const searchBarContainer = document.querySelector('.search-bar-container');
    const selectionColumns = document.querySelector('.selection-columns');
    const navigationButtons = document.querySelector('.navigation-buttons');
    const searchInput = document.getElementById('song-search-input');
    const searchResults = document.getElementById('search-results');
    const selectedTracks = document.getElementById('selected-tracks');
    const searchResultsColumn = document.querySelector('.search-results-column');
    const selectedTracksColumn = document.querySelector('.selected-tracks-column');

    // Handle experiment configuration UI (only toggle visibility, not display)
    if (songSelectionState.isConfigConfirmed) {
        configInputContainer.style.display = 'none';
        configStatus.style.display = 'flex';
        configStatusText.textContent = `Model: ${songSelectionState.selectedModel}`;
    } else {
        configInputContainer.style.display = 'flex';
        configStatus.style.display = 'none';
    }

    // User selection is always visible
    userSelectionSection.style.display = 'block';

    if (songSelectionState.isUserConfirmed) {
        // Hide user input, show status
        userInputContainer.style.display = 'none';
        userStatus.style.display = 'flex';
        userStatusText.textContent = `User: ${songSelectionState.currentUser.name}`;

        // Show track selection UI
        progressIndicator.style.display = 'block';
        searchBarContainer.style.display = 'block';
        selectionColumns.style.display = 'flex';
        navigationButtons.style.display = 'block';

        // Enable search and remove disabled classes
        searchInput.disabled = false;
        searchResults.classList.remove('disabled');
        selectedTracks.classList.remove('disabled');
        searchResultsColumn.classList.remove('disabled');
        selectedTracksColumn.classList.remove('disabled');
    } else {
        // Show user input, hide status
        userInputContainer.style.display = 'flex';
        userStatus.style.display = 'none';

        // Hide track selection UI
        progressIndicator.style.display = 'none';
        searchBarContainer.style.display = 'none';
        selectionColumns.style.display = 'none';
        navigationButtons.style.display = 'none';

        // Disable search and add disabled classes
        searchInput.disabled = true;
        searchResults.classList.add('disabled');
        selectedTracks.classList.add('disabled');
        searchResultsColumn.classList.add('disabled');
        selectedTracksColumn.classList.add('disabled');
    }
}

// Handle search input with debouncing
function handleSearch(event) {
    const query = event.target.value.trim();
    const clearButton = document.getElementById('clear-search');

    // Show/hide clear button
    clearButton.style.display = query ? 'block' : 'none';

    // Clear previous timeout
    if (songSelectionState.searchTimeout) {
        clearTimeout(songSelectionState.searchTimeout);
    }

    if (query === '') {
        songSelectionState.searchResults = [];
        renderSearchResults();
        return;
    }

    // Show loading state
    const searchResultsContainer = document.getElementById('search-results');
    searchResultsContainer.innerHTML = '<p class="empty-state">Searching...</p>';

    // Debounce search API call (wait 300ms after user stops typing)
    songSelectionState.searchTimeout = setTimeout(() => {
        searchTracks(query);
    }, 300);
}

// Search tracks via API
async function searchTracks(query) {
    try {
        const response = await fetch(`/api/search?query=${encodeURIComponent(query)}&limit=50`);
        
        if (!response.ok) {
            throw new Error('Search request failed');
        }

        const tracks = await response.json();
        
        // Map API response to internal format
        songSelectionState.searchResults = tracks.map(track => ({
            id: track.id,
            title: track.track_name,
            artist: track.artist_name,
            album: track.artist_name, // Using artist name as album for now
            image: 'img/track.jpg' // Placeholder image
        }));

        renderSearchResults();
    } catch (error) {
        console.error('Error searching tracks:', error);
        const searchResultsContainer = document.getElementById('search-results');
        searchResultsContainer.innerHTML = '<p class="empty-state">Error searching tracks. Please try again.</p>';
    }
}

// Clear search
function clearSearch() {
    const searchInput = document.getElementById('song-search-input');
    const clearButton = document.getElementById('clear-search');
    
    searchInput.value = '';
    clearButton.style.display = 'none';
    songSelectionState.searchResults = [];
    
    // Clear any pending search timeout
    if (songSelectionState.searchTimeout) {
        clearTimeout(songSelectionState.searchTimeout);
    }
    
    renderSearchResults();
}

// Render search results
function renderSearchResults() {
    const searchResultsContainer = document.getElementById('search-results');
    
    if (songSelectionState.searchResults.length === 0) {
        searchResultsContainer.innerHTML = '<p class="empty-state">Start typing to search for songs...</p>';
        return;
    }

    searchResultsContainer.innerHTML = '';
    
    songSelectionState.searchResults.forEach(track => {
        const isSelected = songSelectionState.selectedTracks.some(t => t.id === track.id);
        const isMaxReached = songSelectionState.selectedTracks.length >= songSelectionState.maxSelections;
        
        const trackCard = createTrackCard(track, isSelected, isMaxReached);
        searchResultsContainer.appendChild(trackCard);
    });
}

// Render selected tracks
function renderSelectedTracks() {
    const selectedTracksContainer = document.getElementById('selected-tracks');
    
    if (songSelectionState.selectedTracks.length === 0) {
        selectedTracksContainer.innerHTML = '<p class="empty-state">No songs selected yet. Search and add songs from the left.</p>';
        return;
    }

    selectedTracksContainer.innerHTML = '';
    
    songSelectionState.selectedTracks.forEach(track => {
        const trackCard = createTrackCard(track, true, false, true);
        selectedTracksContainer.appendChild(trackCard);
    });
}

// Create track card element
function createTrackCard(track, isSelected, isMaxReached, isInSelectedList = false) {
    const card = document.createElement('div');
    card.className = 'song-card';
    card.dataset.trackId = track.id;

    const image = document.createElement('img');
    image.className = 'song-card-image';
    // image.src = track.image;
    image.src = "img/track.jpg";
    image.alt = track.title;
    image.onerror = function() {
        this.src = 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="50" height="50"%3E%3Crect fill="%23ccc" width="50" height="50"/%3E%3C/svg%3E';
    };

    const info = document.createElement('div');
    info.className = 'song-card-info';

    const title = document.createElement('span');
    title.className = 'song-card-title';
    title.textContent = track.title;

    const artist = document.createElement('span');
    artist.className = 'song-card-artist';
    artist.textContent = track.artist;

    info.appendChild(title);
    info.appendChild(artist);

    const actionButton = document.createElement('button');
    actionButton.className = 'song-card-action';
    
    if (isInSelectedList) {
        actionButton.textContent = 'Remove';
        actionButton.classList.add('remove');
        actionButton.onclick = () => removeTrack(track.id);
    } else {
        actionButton.textContent = isSelected ? 'Added' : 'Add';
        actionButton.disabled = isSelected || isMaxReached;
        if (!isSelected && !isMaxReached) {
            actionButton.onclick = () => addTrack(track);
        }
    }

    card.appendChild(image);
    card.appendChild(info);
    card.appendChild(actionButton);

    return card;
}

// Add track to selection
async function addTrack(track) {
    if (songSelectionState.selectedTracks.length >= songSelectionState.maxSelections) {
        return;
    }

    if (!songSelectionState.selectedTracks.some(t => t.id === track.id)) {
        songSelectionState.selectedTracks.push(track);
        
        // Save to database by updating user history
        await updateUserHistory();
        
        updateProgress();
        renderSearchResults();
        renderSelectedTracks();
    }
}

// Remove track from selection
async function removeTrack(trackId) {
    songSelectionState.selectedTracks = songSelectionState.selectedTracks.filter(
        track => track.id !== trackId
    );
    
    // Save to database by updating user history
    await updateUserHistory();
    
    updateProgress();
    renderSearchResults();
    renderSelectedTracks();
}

// Update user history in database
async function updateUserHistory() {
    if (!songSelectionState.currentUser) return;
    
    const trackIds = songSelectionState.selectedTracks.map(t => t.id);
    
    try {
        const response = await fetch(`/api/users/${songSelectionState.currentUser.id}/history`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ track_ids: trackIds })
        });
        
        if (!response.ok) {
            console.error('Failed to update user history');
        }
    } catch (error) {
        console.error('Error updating user history:', error);
    }
}

// Save user experiment to database
async function saveUserExperiment() {
    if (!songSelectionState.currentUser) return;
    
    const history = songSelectionState.selectedTracks.map(t => t.id);
    const modelName = songSelectionState.selectedModel || 'NeuContextAttn';
    
    if (songSelectionState.currentExperimentId) {
        // Update existing experiment history
        await updateExperimentHistory();
    } else {
        // Create new experiment
        try {
            const response = await fetch('/api/experiments', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    user_id: songSelectionState.currentUser.id,
                    history: history,
                    model_name: modelName
                })
            });
            
            if (response.ok) {
                const experiment = await response.json();
                songSelectionState.currentExperimentId = experiment.id;
            }
        } catch (error) {
            console.error('Error saving experiment:', error);
        }
    }
}

// Update experiment history in database
async function updateExperimentHistory() {
    if (!songSelectionState.currentExperimentId) {
        // Create experiment if it doesn't exist
        await saveUserExperiment();
        return;
    }
    
    const history = songSelectionState.selectedTracks.map(t => t.id);
    
    try {
        const response = await fetch(`/api/experiments/${songSelectionState.currentExperimentId}/history`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ history: history })
        });
        
        if (!response.ok) {
            console.error('Failed to update experiment history');
        }
    } catch (error) {
        console.error('Error updating experiment history:', error);
    }
}

// Remove user from database
async function removeUser() {
    if (!songSelectionState.currentUser || !songSelectionState.currentUser.name) {
        return;
    }

    const userName = songSelectionState.currentUser.name;
    
    if (!confirm(`Are you sure you want to remove user "${userName}" and all their experiments?`)) {
        return;
    }

    try {
        const response = await fetch(`/api/users/${songSelectionState.currentUser.id}`, {
            method: 'DELETE'
        });
        
        if (!response.ok) {
            alert('Failed to remove user');
            return;
        }
        
        console.log(`Removed user ${userName} from database`);
    } catch (error) {
        console.error('Error removing user:', error);
        alert('Failed to remove user');
        return;
    }

    // Reset state
    songSelectionState.currentUser = null;
    songSelectionState.isUserConfirmed = false;
    songSelectionState.selectedTracks = [];
    songSelectionState.searchResults = [];
    songSelectionState.currentExperimentId = null;

    const userInput = document.getElementById('user-input');
    userInput.value = '';

    await populateUserDatalist();

    updateUIState();
    renderSearchResults();
    renderSelectedTracks();
    updateProgress();
}

// Rename user
async function renameUser() {
    if (!songSelectionState.currentUser || !songSelectionState.currentUser.name) {
        return;
    }

    const oldUserName = songSelectionState.currentUser.name;
    const newUserName = prompt(`Enter a new name for user "${oldUserName}":`, oldUserName);
    
    if (!newUserName || newUserName.trim() === '') {
        return;
    }
    
    const trimmedNewName = newUserName.trim();
    
    if (trimmedNewName.toLowerCase() === oldUserName.toLowerCase()) {
        return;
    }
    
    const existingUser = await findUserByName(trimmedNewName);
    if (existingUser) {
        alert(`A user with the name "${trimmedNewName}" already exists. Please choose a different name.`);
        return;
    }
    
    try {
        const response = await fetch(`/api/users/${songSelectionState.currentUser.id}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: trimmedNewName })
        });
        
        if (!response.ok) {
            alert('Failed to rename user');
            return;
        }
        
        songSelectionState.currentUser.name = trimmedNewName;
        
        const userStatusText = document.getElementById('user-status-text');
        userStatusText.textContent = `User: ${trimmedNewName}`;
        
        await populateUserDatalist();
        
        console.log(`Renamed user from "${oldUserName}" to "${trimmedNewName}"`);
        alert(`User successfully renamed to "${trimmedNewName}"`);
    } catch (error) {
        console.error('Error renaming user:', error);
        alert('Failed to rename user');
    }
}

// Export current user's tracks to a JSON file
function exportUserTracks() {
    if (!songSelectionState.currentUser || !songSelectionState.currentUser.name) {
        alert('Please confirm a user before exporting.');
        return;
    }

    if (songSelectionState.selectedTracks.length === 0) {
        alert('No tracks to export.');
        return;
    }

    const dataToExport = {
        userName: songSelectionState.currentUser.name,
        userId: songSelectionState.currentUser.id,
        tracks: songSelectionState.selectedTracks
    };

    const dataStr = JSON.stringify(dataToExport, null, 2);
    const dataBlob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(dataBlob);

    const a = document.createElement('a');
    a.href = url;
    const safeUserName = songSelectionState.currentUser.name.replace(/[^a-z0-9]/gi, '_').toLowerCase();
    a.download = `${safeUserName}_music_selection.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    console.log('User tracks exported.');
}

// Import user tracks from a JSON file
async function importUserTracks(event) {
    const file = event.target.files[0];
    if (!file) {
        return;
    }

    const reader = new FileReader();
    reader.onload = async function(e) {
        try {
            const importedData = JSON.parse(e.target.result);

            if (!importedData.tracks || !Array.isArray(importedData.tracks)) {
                throw new Error('Invalid file format: "tracks" array not found.');
            }

            if (songSelectionState.selectedTracks.length > 0) {
                if (!confirm('This will overwrite your current selection. Are you sure you want to continue?')) {
                    event.target.value = '';
                    return;
                }
            }

            let importedTracks = importedData.tracks.filter(t => t.id && t.title && t.artist);
            if (importedTracks.length > songSelectionState.maxSelections) {
                alert(`The imported file contains ${importedTracks.length} songs. The list will be truncated to the maximum of ${songSelectionState.maxSelections}.`);
                importedTracks = importedTracks.slice(0, songSelectionState.maxSelections);
            }

            songSelectionState.selectedTracks = importedTracks;

            // Update user history in database
            await updateUserHistory();
            
            renderSelectedTracks();
            renderSearchResults();
            updateProgress();

            alert(`${importedTracks.length} tracks successfully imported for user ${songSelectionState.currentUser.name}.`);

        } catch (error) {
            alert(`Error importing file: ${error.message}`);
            console.error('Import error:', error);
        } finally {
            event.target.value = '';
        }
    };

    reader.readAsText(file);
}

// Clear all selected tracks for current user
async function clearTracks() {
    if (!songSelectionState.currentUser || !songSelectionState.currentUser.name) {
        return;
    }

    if (!confirm('Are you sure you want to clear all selected tracks? This action cannot be undone.')) {
        return;
    }

    songSelectionState.selectedTracks = [];
    
    // Update user history in database
    await updateUserHistory();

    renderSearchResults();
    renderSelectedTracks();
    updateProgress();

    console.log('Cleared all tracks for user:', songSelectionState.currentUser.name);
}

// Update progress indicator
function updateProgress() {
    const count = songSelectionState.selectedTracks.length;
    const percentage = (count / songSelectionState.maxSelections) * 100;
    
    document.getElementById('selection-count').textContent = `${count} `;
    document.getElementById('progress-fill').style.width = `${percentage}%`;

    // Show/hide clear tracks button
    const clearTracksBtn = document.getElementById('clear-tracks-btn');
    if (count > 0) {
        clearTracksBtn.style.display = 'block';
    } else {
        clearTracksBtn.style.display = 'none';
    }

    // Enable/disable continue button
    const continueButton = document.getElementById('continue-to-recommendations');
    if (count > 0 && count <= songSelectionState.maxSelections) {
        continueButton.disabled = false;
        continueButton.classList.remove('disabled-button');
    } else {
        continueButton.disabled = true;
        continueButton.classList.add('disabled-button');
    }
}

// Proceed to recommendations page
async function proceedToRecommendations() {
    const selectedCount = songSelectionState.selectedTracks.length;
    if (selectedCount > 0 && selectedCount <= songSelectionState.maxSelections) {
        // Save experiment before proceeding
        await saveUserExperiment();
        
        // Store in sessionStorage for the recommendation page
        sessionStorage.setItem('selectedTracks', JSON.stringify(songSelectionState.selectedTracks));
        sessionStorage.setItem('currentUser', JSON.stringify(songSelectionState.currentUser));
        sessionStorage.setItem('currentExperimentId', JSON.stringify(songSelectionState.currentExperimentId));
        sessionStorage.setItem('selectedModel', songSelectionState.selectedModel);
        
        // Hide config button when leaving song selection page
        const configToggleBtn = document.getElementById('config-toggle-btn');
        if (configToggleBtn) {
            configToggleBtn.classList.add('hidden');
        }
        
        // Reset auto-trigger flag before showing page
        if (typeof window.autoTriggerExecuted !== 'undefined') {
            window.autoTriggerExecuted = false;
        }
        
        document.getElementById('song-selection-page').style.display = 'none';
        document.getElementById('recommendation-page').style.display = 'flex';
        
        initializeRecommendationPage();
        
        console.log('Selected tracks:', songSelectionState.selectedTracks);
        console.log('Current user:', songSelectionState.currentUser);
        console.log('Experiment ID:', songSelectionState.currentExperimentId);
        console.log('Selected model:', songSelectionState.selectedModel);
    }
}

// Export selected tracks getter
function getSelectedTracks() {
    return songSelectionState.selectedTracks;
}

// Initialize when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initializeSongSelection);
} else {
    initializeSongSelection();
}
