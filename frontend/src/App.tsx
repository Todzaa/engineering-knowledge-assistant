import { useState, useEffect } from 'react';
import './App.css';

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  // NOWY STAN: Przechowuje listę dokumentów pobraną z bazy
  const [documents, setDocuments] = useState<any[]>([]);

  // NOWA FUNKCJA: Odpytuje backend o listę wgranych plików
  const fetchDocuments = async () => {
    try {
      const response = await fetch('http://localhost:8000/documents');
      if (response.ok) {
        const data = await response.json();
        setDocuments(data);
      }
    } catch (err) {
      console.error("Nie udało się pobrać historii dokumentów", err);
    }
  };

  // HOOK: Uruchamia pobieranie listy automatycznie przy ładowaniu strony
  useEffect(() => {
    fetchDocuments();
  }, []);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files.length > 0) {
      setFile(event.target.files[0]);
      setError(null);
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setError("Wybierz najpierw plik!");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        let errorMessage = 'Nieznany błąd serwera';
        try {
          const errorData = await response.json();
          errorMessage = errorData.detail || errorMessage;
        } catch {
          errorMessage = `Błąd HTTP: ${response.status}`;
        }
        throw new Error(errorMessage);
      }

      const data = await response.json();
      setResult(data);

      // SUKCES: Jeśli wgraliśmy plik, odświeżamy tabelę, żeby pokazać go na liście
      fetchDocuments();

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

      {error && <div className="error-message">❌ {error}</div>}

      {result && (
        <div className="result-section">
          <h2>Sukces! Plik wgrany i zapisany w bazie.</h2>
          <p><strong>Zapisano jako:</strong> {result.filename}</p>
          <p><strong>Liczba stron:</strong> {result.pages}</p>
        </div>
      )}

      {/* NOWA SEKCJA: Wyświetlanie historii dokumentów z PostgreSQL */}
      <div className="documents-section" style={{ marginTop: '40px' }}>
        <h2>Historia wgranych instrukcji</h2>
        {documents.length === 0 ? (
          <p>Brak wgranych dokumentów w bazie.</p>
        ) : (
          <table style={{ width: '100%', textAlign: 'left', borderCollapse: 'collapse' }}>
            <thead>
              <tr style={{ borderBottom: '2px solid #ccc' }}>
                <th>ID</th>
                <th>Nazwa pliku</th>
                <th>Liczba stron</th>
                <th>Data wgrania</th>
              </tr>
            </thead>
            <tbody>
              {documents.map((doc) => (
                <tr key={doc.id} style={{ borderBottom: '1px solid #eee' }}>
                  <td>{doc.id}</td>
                  <td>{doc.filename}</td>
                  <td>{doc.page_count}</td>
                  <td>{new Date(doc.upload_date).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

export default App;
