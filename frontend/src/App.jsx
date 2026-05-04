import React, { useEffect, useRef, useState } from 'react';

const host = window.location.hostname || 'localhost';
const DEFAULT_API_URLS = import.meta.env.VITE_API_URL
  ? [import.meta.env.VITE_API_URL]
  : [`http://${host}:8000`];

function App() {
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URLS[0]);
  const [apiChecked, setApiChecked] = useState(false);
  const [result, setResult] = useState({
    plate: '',
    status: 'waiting',
  });
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState('live');
  const [plates, setPlates] = useState([]);
  const [plateInput, setPlateInput] = useState('');
  const [ownerInput, setOwnerInput] = useState('');
  const [adminMessage, setAdminMessage] = useState('');
  const [failedVideoUrls, setFailedVideoUrls] = useState([]);
  const [cameraStatus, setCameraStatus] = useState(null);
  const [drawnFrameCount, setDrawnFrameCount] = useState(0);
  const [browserCameraLabel, setBrowserCameraLabel] = useState('');
  const [detections, setDetections] = useState([]);
  const videoRef = useRef(null);
  const captureCanvasRef = useRef(null);

  useEffect(() => {
    const checkApi = async () => {
      for (const candidate of DEFAULT_API_URLS) {
        try {
          const response = await fetch(`${candidate}/`, {
            cache: 'no-store',
          });

          if (response.ok) {
            setApiUrl(candidate);
            break;
          }
        } catch (err) {
          // try next URL
        }
      }

      setApiChecked(true);
    };

    checkApi();
  }, []);

  useEffect(() => {
    if (!apiChecked) {
      return;
    }

    const pollResult = async () => {
      try {
        const response = await fetch(`${apiUrl}/result`, {
          cache: 'no-store',
        });

        if (!response.ok) {
          throw new Error(`Request failed: ${response.status}`);
        }

        const data = await response.json();
        setResult(data);
        setError('');
      } catch (err) {
        setError('Backend is not reachable');
      }
    };

    pollResult();
    const intervalId = window.setInterval(pollResult, 500);

    return () => window.clearInterval(intervalId);
  }, [apiUrl, apiChecked]);

  useEffect(() => {
    if (!apiChecked || activeTab !== 'admin') {
      return;
    }

    loadPlates();
  }, [activeTab, apiChecked, apiUrl]);

  useEffect(() => {
    if (!apiChecked || activeTab !== 'live') {
      return;
    }

    let stopped = false;
    let mediaStream;
    let analysisIntervalId;
    let statusIntervalId;
    let analysisInFlight = false;
    setDrawnFrameCount(0);

    const pollCamera = async () => {
      try {
        const response = await fetch(`${apiUrl}/camera_status`, {
          cache: 'no-store',
        });

        if (!response.ok) {
          throw new Error(`Request failed: ${response.status}`);
        }

        const data = await response.json();
        setCameraStatus(data);
      } catch (err) {
        setCameraStatus(null);
      }
    };

    const stopStream = () => {
      if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
      }
      mediaStream = null;
    };

    const startBrowserCamera = async () => {
      try {
        const initialStream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },
          audio: false,
        });

        mediaStream = initialStream;
        let selectedTrack = initialStream.getVideoTracks()[0];

        const devices = await navigator.mediaDevices.enumerateDevices();
        const continuityDevice = devices.find((device) => {
          const label = device.label.toLowerCase();
          return (
            device.kind === 'videoinput' &&
            (label.includes('iphone') || label.includes('continuity'))
          );
        });

        if (continuityDevice && selectedTrack?.getSettings().deviceId !== continuityDevice.deviceId) {
          stopStream();
          mediaStream = await navigator.mediaDevices.getUserMedia({
            video: {
              deviceId: { exact: continuityDevice.deviceId },
              width: { ideal: 1280 },
              height: { ideal: 720 },
              frameRate: { ideal: 30 },
            },
            audio: false,
          });
          selectedTrack = mediaStream.getVideoTracks()[0];
        }

        if (stopped) {
          stopStream();
          return;
        }

        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream;
          await videoRef.current.play();
        }

        setBrowserCameraLabel(selectedTrack?.label || continuityDevice?.label || 'Browser camera');
        setError('');
      } catch (err) {
        if (!stopped) {
          setError('Browser cannot open Continuity Camera');
        }
      }
    };

    const sendFrameForAnalysis = async () => {
      const video = videoRef.current;
      const canvas = captureCanvasRef.current;
      if (
        analysisInFlight ||
        !video ||
        !canvas ||
        video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
        video.videoWidth === 0
      ) {
        return;
      }

      analysisInFlight = true;
      try {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const context = canvas.getContext('2d');
        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        const blob = await new Promise((resolve) => {
          canvas.toBlob(resolve, 'image/jpeg', 0.75);
        });

        if (!blob || stopped) {
          return;
        }

        const formData = new FormData();
        formData.append('file', blob, 'frame.jpg');
        const response = await fetch(`${apiUrl}/analyze_frame`, {
          method: 'POST',
          body: formData,
        });

        if (response.ok) {
          const data = await response.json();
          setDetections(data.detections || []);
          if (data.result) {
            setResult(data.result);
          }
          setDrawnFrameCount((currentCount) => currentCount + 1);
        }
      } catch (err) {
        if (!stopped) {
          setError('Backend cannot analyze camera frame');
        }
      } finally {
        analysisInFlight = false;
      }
    };

    pollCamera();
    startBrowserCamera();
    statusIntervalId = window.setInterval(pollCamera, 1000);
    analysisIntervalId = window.setInterval(sendFrameForAnalysis, 700);

    return () => {
      stopped = true;
      window.clearInterval(statusIntervalId);
      window.clearInterval(analysisIntervalId);
      stopStream();
    };
  }, [apiChecked, activeTab, apiUrl]);

  const loadPlates = async () => {
    try {
      const response = await fetch(`${apiUrl}/plates`, {
        cache: 'no-store',
      });

      if (!response.ok) {
        throw new Error('Failed to load plates');
      }

      const data = await response.json();
      setPlates(data);
      setAdminMessage('');
    } catch (err) {
      setAdminMessage('Не удалось загрузить данные администратора.');
    }
  };

  const addPlate = async (event) => {
    event.preventDefault();
    setAdminMessage('');

    const plate = plateInput.trim().toUpperCase();
    const owner = ownerInput.trim();

    if (!plate || !owner) {
      setAdminMessage('Введите номер и имя владельца.');
      return;
    }

    try {
      const response = await fetch(`${apiUrl}/plates`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ plate, owner }),
      });

      const data = await response.json();
      if (!response.ok) {
        setAdminMessage(data.detail || 'Не удалось добавить запись.');
        return;
      }

      setPlateInput('');
      setOwnerInput('');
      setAdminMessage('Номер зарегистрирован.');
      loadPlates();
    } catch (err) {
      setAdminMessage('Ошибка при добавлении записи.');
    }
  };

  const deletePlate = async (plate) => {
    setAdminMessage('');

    try {
      const response = await fetch(`${apiUrl}/plates/${encodeURIComponent(plate)}`, {
        method: 'DELETE',
      });

      const data = await response.json();
      if (!response.ok) {
        setAdminMessage(data.detail || 'Не удалось удалить запись.');
        return;
      }

      setAdminMessage('Запись удалена.');
      loadPlates();
    } catch (err) {
      setAdminMessage('Ошибка при удалении.');
    }
  };

  const handleVideoError = () => {
    setFailedVideoUrls((previousFailed) =>
      previousFailed.includes(apiUrl) ? previousFailed : [...previousFailed, apiUrl],
    );
    setError('Video frame is not reachable');
  };

  const isSuccess = result.status === 'success';
  const cameraStatusText = cameraStatus
    ? `browser Continuity Camera | ${browserCameraLabel || 'selecting camera'} | backend_frame=${
        cameraStatus.frame_number || 0
      } | sent=${drawnFrameCount} | has_frame=${
        cameraStatus.has_frame ? 'yes' : 'no'
      } | motion=${cameraStatus.motion_score ?? 0}`
    : `browser Continuity Camera | ${browserCameraLabel || 'selecting camera'} | sent=${drawnFrameCount}`;

  return (
    <main className="app-shell">
      <section className="dashboard">
        <header className="topbar">
          <div>
            <p className="eyebrow">Continuity Camera</p>
            <h1>License plate detection</h1>
          </div>
          <span className={error ? 'status-pill error-pill' : 'status-pill'}>
            {error || 'Backend online'}
          </span>
        </header>

        <div className="tab-bar">
          <button
            type="button"
            className={activeTab === 'live' ? 'tab-button active' : 'tab-button'}
            onClick={() => setActiveTab('live')}
          >
            Live
          </button>
          <button
            type="button"
            className={activeTab === 'admin' ? 'tab-button active' : 'tab-button'}
            onClick={() => setActiveTab('admin')}
          >
            Admin
          </button>
        </div>

        {activeTab === 'live' ? (
          <>
            <section className="video-panel">
              <video
                ref={videoRef}
                className="video-feed"
                aria-label="Live Continuity Camera stream"
                autoPlay
                muted
                playsInline
              />
              <div className="detection-overlay">
                {detections.map((detection, index) => {
                  const video = videoRef.current;
                  const videoWidth = video?.videoWidth || 1;
                  const videoHeight = video?.videoHeight || 1;
                  const left = `${(detection.x1 / videoWidth) * 100}%`;
                  const top = `${(detection.y1 / videoHeight) * 100}%`;
                  const width = `${((detection.x2 - detection.x1) / videoWidth) * 100}%`;
                  const height = `${((detection.y2 - detection.y1) / videoHeight) * 100}%`;
                  const label = detection.label || detection.class_name || 'plate';

                  return (
                    <div
                      className="detection-box"
                      key={`${detection.x1}-${detection.y1}-${index}`}
                      style={{ left, top, width, height }}
                    >
                      <span>{label}</span>
                    </div>
                  );
                })}
              </div>
              <canvas ref={captureCanvasRef} className="capture-canvas" aria-hidden="true" />
              {drawnFrameCount === 0 && (
                <div className="video-placeholder">Waiting for Continuity Camera...</div>
              )}
              <div className="camera-debug">{cameraStatusText}</div>
            </section>

            <section className="result-panel">
              <div>
                <p className="label">Plate number</p>
                <strong>{result.plate || 'Waiting...'}</strong>
              </div>

              <div>
                <p className="label">Status</p>
                <span className={isSuccess ? 'result-status success' : 'result-status'}>
                  {result.status}
                </span>
              </div>

              {result.confidence && (
                <div>
                  <p className="label">Confidence</p>
                  <span>{result.confidence}</span>
                </div>
              )}

              {result.in_database !== undefined && (
                <div>
                  <p className="label">In Database</p>
                  <span className={result.in_database ? 'result-status success' : 'result-status'}>
                    {result.in_database ? 'Yes' : 'No'}
                  </span>
                </div>
              )}
            </section>
          </>
        ) : (
          <section className="admin-panel">
            <div className="admin-card">
              <p className="label">Register a new plate</p>
              <form className="admin-form" onSubmit={addPlate}>
                <input
                  className="admin-input"
                  value={plateInput}
                  onChange={(event) => setPlateInput(event.target.value)}
                  placeholder="KZ111AA11"
                />
                <input
                  className="admin-input"
                  value={ownerInput}
                  onChange={(event) => setOwnerInput(event.target.value)}
                  placeholder="Owner name"
                />
                <button className="admin-submit" type="submit">
                  Add plate
                </button>
              </form>
              <p className={`admin-message ${adminMessage && adminMessage.includes('Ошибка') ? 'error' : ''}`}>
                {adminMessage}
              </p>
            </div>

            <div className="admin-table-card">
              <div className="admin-table-header">
                <p className="label">Registered plates</p>
                <button type="button" className="admin-refresh" onClick={loadPlates}>
                  Refresh
                </button>
              </div>
              <table className="admin-table">
                <thead>
                  <tr>
                    <th>Plate</th>
                    <th>Owner</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {plates.length === 0 ? (
                    <tr>
                      <td colSpan="3">No registered plates yet.</td>
                    </tr>
                  ) : (
                    plates.map((record) => (
                      <tr key={record.plate}>
                        <td>{record.plate}</td>
                        <td>{record.owner}</td>
                        <td>
                          <button
                            type="button"
                            className="delete-button"
                            onClick={() => deletePlate(record.plate)}
                          >
                            Delete
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </section>
    </main>
  );
}

export default App;
