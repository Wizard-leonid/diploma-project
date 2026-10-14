package main

import (
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/PuerkitoBio/goquery"
)

type Document struct {
	Title      string    `json:"title"`
	URL        string    `json:"url"`
	PDFUrl     string    `json:"pdf_url"`
	Updated    time.Time `json:"updated"`
	LocalPath  string    `json:"local_path"`
	Processed  bool      `json:"processed"`
	HasPDF     bool      `json:"has_pdf"`
}

type Parser struct {
	BaseURL      string
	DocsDir      string
	MetadataFile string
	Documents    map[string]*Document
	Client       *http.Client
}

func NewParser(docsDir string) *Parser {
	tr := &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true},
	}
	client := &http.Client{
		Transport: tr,
		Timeout:   60 * time.Second,
	}

	return &Parser{
		BaseURL:      "https://fstec.ru",
		DocsDir:      docsDir,
		MetadataFile: "metadata.json",
		Documents:    make(map[string]*Document),
		Client:       client,
	}
}

func (p *Parser) LoadMetadata() error {
	if _, err := os.Stat(p.MetadataFile); os.IsNotExist(err) {
		return nil
	}
	data, err := os.ReadFile(p.MetadataFile)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, &p.Documents)
}

func (p *Parser) SaveMetadata() error {
	data, err := json.MarshalIndent(p.Documents, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(p.MetadataFile, data, 0644)
}

func (p *Parser) doGet(url string) (*http.Response, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
	return p.Client.Do(req)
}

// projectRoot возвращает корень проекта.
// Предполагается, что бинарник лежит в <project>/docs_parser/.
func projectRoot() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	exe, err = filepath.EvalSymlinks(exe)
	if err != nil {
		return "", err
	}
	return filepath.Dir(filepath.Dir(exe)), nil
}

// SanitizeFilename очищает имя файла от запрещённых символов.
func SanitizeFilename(name string) string {
	// Удаляем символы замены (могут появиться при некорректной декодировке)
	name = strings.ReplaceAll(name, "", "")

	// Заменяем запрещённые в именах файлов символы на "_"
	re := regexp.MustCompile(`[<>:"/\\|?*\x00-\x1F]`)
	safe := re.ReplaceAllString(name, "_")

	// Сжимаем множественные пробелы и подчеркивания
	safe = strings.Join(strings.Fields(safe), " ")
	safe = strings.TrimSpace(safe)

	// Обрезаем по рунам (символам), а не по байтам
	runes := []rune(safe)
	if len(runes) > 150 {
		safe = string(runes[:150])
	}

	safe = strings.TrimRight(safe, " _")

	return safe
}

// GenerateUniqueFilename создаёт уникальное имя: Название_ГГГГ-ММ-ДД.pdf
// + обрезаем длинные названия документов, чтобы влезло в лимит 255 байт
func GenerateUniqueFilename(title string, updated time.Time, url string) string {
	safeTitle := SanitizeFilename(title)
	var uniquePart string

	if !updated.IsZero() {
		uniquePart = updated.Format("2006-01-02")
	} else {
		h := sha256.Sum256([]byte(url))
		uniquePart = hex.EncodeToString(h[:])[:8]
	}

	// Формируем полное имя
	suffix := fmt.Sprintf("_%s.pdf", uniquePart)

	// Проверяем длину в байтах (лимит Linux: 255 байт)
	fullName := safeTitle + suffix
	if len([]byte(fullName)) > 255 {
		maxTitleBytes := 255 - len([]byte(suffix))
		runes := []rune(safeTitle)
		for len(runes) > 0 {
			truncated := string(runes)
			if len([]byte(truncated)) <= maxTitleBytes {
				safeTitle = truncated
				break
			}
			runes = runes[:len(runes)-1]
		}
		safeTitle = strings.TrimRight(safeTitle, " _")
		fullName = safeTitle + suffix
	}
	return fullName
}

func (p *Parser) ProcessAllDocuments() error {
	targetURL := p.BaseURL + "/tekhnicheskaya-zashchita-informatsii/dokumenty-tzi"
	log.Printf("Парсинг страницы: %s", targetURL)

	if err := p.LoadMetadata(); err != nil {
		log.Printf("Не удалось загрузить метаданные, начинаем с нуля: %v", err)
	}

	resp, err := p.doGet(targetURL)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return err
	}

	excludeKeywords := []string{
		"доклад",
		"ежегодный план",
		"план инспекционного контроля",
		"информация о результатах проведенных проверок",
	}

	savedCount := 0
	skippedNoPDF := 0

	doc.Find("a[href*='/dokumenty/']").Each(func(i int, s *goquery.Selection) {
		href, exists := s.Attr("href")
		if !exists {
			return
		}

		title := strings.TrimSpace(s.Text())
		if title == "" {
			title = strings.TrimSpace(s.Parent().Text())
		}

		if strings.Count(href, "/") < 4 || strings.Contains(href, "/dokumenty-tzi") {
			return
		}

		fullURL := p.BaseURL + href
		titleLower := strings.ToLower(title)

		for _, keyword := range excludeKeywords {
			if strings.Contains(titleLower, keyword) {
				return
			}
		}

		if existing, ok := p.Documents[fullURL]; ok && existing.Processed {
			if existing.HasPDF {
				log.Printf("  ○ Уже скачан ранее: %s", existing.LocalPath)
			} else {
				log.Printf("  ○ Пропущен ранее: PDF не найден (%s)", existing.Title)
			}
			return
		}

		log.Printf("→ Обработка: %s", title)

		parsedDoc, err := p.fetchDocumentPage(fullURL)
		if err != nil {
			log.Printf("  ⚠ Ошибка чтения страницы документа: %v", err)
			return
		}

		if parsedDoc.PDFUrl == "" {
			log.Printf("  ⊘ Пропущено: PDF не найден на странице (HTML не сохраняем)")
			p.Documents[fullURL] = &Document{
				URL:       fullURL,
				Title:     parsedDoc.Title,
				Updated:   parsedDoc.Updated,
				Processed: true,
				HasPDF:    false,
			}
			p.SaveMetadata()
			skippedNoPDF++
			return
		}

		filename := GenerateUniqueFilename(parsedDoc.Title, parsedDoc.Updated, fullURL)
		localPath := filepath.Join(p.DocsDir, filename)

		if _, err := os.Stat(localPath); err == nil {
			log.Printf("  ○ Файл уже существует в папке: %s", filename)
			p.Documents[fullURL] = &Document{
				URL:       fullURL,
				Title:     parsedDoc.Title,
				Updated:   parsedDoc.Updated,
				PDFUrl:    parsedDoc.PDFUrl,
				LocalPath: localPath,
				Processed: true,
				HasPDF:    true,
			}
			p.SaveMetadata()
			return
		}

		log.Printf("  ↓ Скачивание в: %s", filename)
		if err := p.downloadFile(parsedDoc.PDFUrl, localPath); err != nil {
			log.Printf("  ✗ Ошибка скачивания: %v", err)
			return
		}

		p.Documents[fullURL] = &Document{
			URL:       fullURL,
			Title:     parsedDoc.Title,
			Updated:   parsedDoc.Updated,
			PDFUrl:    parsedDoc.PDFUrl,
			LocalPath: localPath,
			Processed: true,
			HasPDF:    true,
		}
		p.SaveMetadata()
		savedCount++

		time.Sleep(200 * time.Millisecond)
	})

	log.Printf("\nИтого: успешно скачано %d, пропущено (нет PDF) %d", savedCount, skippedNoPDF)
	return nil
}

func (p *Parser) fetchDocumentPage(url string) (*Document, error) {
	resp, err := p.doGet(url)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return nil, err
	}

	title := strings.TrimSpace(doc.Find("h1").First().Text())
	if title == "" {
		title = strings.TrimSpace(doc.Find("title").Text())
	}

	updated := time.Time{}
	doc.Find("div").Each(func(i int, s *goquery.Selection) {
		text := s.Text()
		if strings.Contains(text, "Обновлено:") {
			re := regexp.MustCompile(`Обновлено:\s*(\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2})`)
			matches := re.FindStringSubmatch(text)
			if len(matches) > 1 {
				if t, err := time.Parse("02.01.2006 15:04", matches[1]); err == nil {
					updated = t
				}
			}
		}
	})

	pdfURL := ""
	doc.Find("a[href$='.pdf'], a[href*='.pdf']").Each(func(i int, s *goquery.Selection) {
		if href, exists := s.Attr("href"); exists {
			if strings.Contains(href, ".pdf") {
				pdfURL = href
				if !strings.HasPrefix(pdfURL, "http") {
					pdfURL = p.BaseURL + pdfURL
				}
			}
		}
	})

	return &Document{
		Title:   title,
		Updated: updated,
		PDFUrl:  pdfURL,
	}, nil
}

func (p *Parser) downloadFile(url, destPath string) error {
	resp, err := p.doGet(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP статус: %d", resp.StatusCode)
	}

	file, err := os.Create(destPath)
	if err != nil {
		return err
	}
	defer file.Close()

	_, err = io.Copy(file, resp.Body)
	return err
}

func (p *Parser) RunPythonScript(rootDir string) error {
	scriptPath := filepath.Join(rootDir, "ingest.py")
	if _, err := os.Stat(scriptPath); os.IsNotExist(err) {
		return fmt.Errorf("скрипт не найден: %s", scriptPath)
	}

	pythonBin := os.Getenv("PYTHON_BIN")
	if pythonBin == "" {
		pythonBin = "python3"
	}

	log.Printf("Рабочая директория: %s", rootDir)
	log.Printf("Интерпретатор: %s", pythonBin)
	log.Printf("Скрипт: %s", scriptPath)

	cmd := exec.Command(pythonBin, "ingest.py")
	cmd.Dir = rootDir
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = append(os.Environ(), "PYTHONUNBUFFERED=1")

	return cmd.Run()
}

func main() {
	currentDir, err := os.Getwd()
	if err != nil {
		log.Fatalf("Не удалось определить текущую директорию: %v", err)
	}

	docsDir := filepath.Join(currentDir, "..", "legal_docs")

	log.Printf("Текущая директория: %s", currentDir)
	log.Printf("Директория для документов: %s", docsDir)

	absDocsDir, err := filepath.Abs(docsDir)
	if err != nil {
		log.Fatalf("Не удалось получить абсолютный путь: %v", err)
	}
	log.Printf("Абсолютный путь к директории документов: %s", absDocsDir)

	if err := os.MkdirAll(absDocsDir, 0755); err != nil {
		log.Fatalf("Ошибка создания директории %s: %v", absDocsDir, err)
	}

	parser := NewParser(absDocsDir)

	log.Printf("Parser.DocsDir: %s", parser.DocsDir)

	log.Println("=== Начало обработки документов ФСТЭК (ТЗИ) ===")
	if err := parser.ProcessAllDocuments(); err != nil {
		log.Fatalf("Ошибка обработки: %v", err)
	}

	scriptDir := filepath.Join(currentDir, "..")
	log.Println("=== Запуск обновления векторной БД ===")
	if err := parser.RunPythonScript(scriptDir); err != nil {
		log.Printf("Предупреждение: %v", err)
	}

	log.Println("=== Готово! ===")
}
