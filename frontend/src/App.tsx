import { useState } from 'react';
import './App.css';

function App() {
  // Stan aplikacji (wybrany plik, status ładowania i wynik z serwera)
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  // Funkcja, która uruchamia się, gdy wybierzesz plik z dysku
  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files.length > 0) {
      setFile(event.target.files[0]);
      setError(null); // Czyścimy ewentualne stare błędy
    }
  };

  // Funkcja, która wysyła plik na serwer po kliknięciu "Wgraj PDF"
  const handleUpload = async () => {
    if (!file) {
      setError("Wybierz najpierw plik!");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    // Pakujemy plik w specjalny format 'multipart/form-data', taki sam jakiego wymagał Swagger
    const formData = new FormData();
    formData.append('file', file);

    try {
      // Żądanie do backendu
      const response = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData,
      });

      // Dokładny komunikat z backendu
      if (!response.ok) {
        let errorMessage = 'Nieznany błąd serwera';
        try {
          const errorData = await response.json();
          errorMessage = errorData.detail || errorMessage;
        } catch (e) {
          // Jeśli odpowiedź nie jest w JSON (np. błąd 500 z serwera)
          errorMessage = `Błąd HTTP: ${response.status}`;
        }
        throw new Error(errorMessage);
      }
      // Zapis odpowiedzi do stanu
      const data = await response.json();
      setResult(data);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <h1>Engineering Knowledge Assistant 🧠</h1>
      <p>Wgraj dokumentację inżynieryjną (PDF), aby rozpocząć analizę.</p>

      {/* Sekcja wyboru pliku */}
      <div className="upload-section">
        <input
          type="file"
          accept="application/pdf"
          onChange={handleFileChange}
        />
        <button
          onClick={handleUpload}
          disabled={!file || loading}
        >
          {loading ? 'Przetwarzanie...' : 'Wgraj PDF'}
        </button>
      </div>

      {/* Wyświetlanie błędów */}
      {error && <div className="error-message">❌ {error}</div>}

      {/* Wyświetlanie wyników z serwera */}
      {result && (
        <div className="result-section">
          <h2>Sukces! Plik przeanalizowany.</h2>
          <p><strong>Zapisano jako:</strong> {result.filename}</p>
          <p><strong>Liczba stron:</strong> {result.pages}</p>
          <p><strong>Znalezionych znaków:</strong> {result.total_characters}</p>

          <div className="text-preview">
            <h3>Podgląd tekstu:</h3>
            <p>{result.text_preview}</p>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
