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

// Используем те же структуры, что и в парсере фстэка
type Document struct {
	SourceID     string    `json:"source_id"`
	SourceName   string    `json:"source_name"`
	ShortName    string    `json:"short_name"`
	Issuer       string    `json:"issuer"`
	IssuerCode   string    `json:"issuer_code"`
	DocType      string    `json:"doc_type"`
	DocNumber    string    `json:"doc_number"`
	DocDate      string    `json:"doc_date"`
	IsOutdated   bool      `json:"is_outdated"`
	SupersededBy *string   `json:"superseded_by"`
	Status       string    `json:"status"`
	Categories   []string  `json:"categories"`
	URL          string    `json:"url,omitempty"`
	LocalPath    string    `json:"local_path,omitempty"`
	Hash         string    `json:"hash,omitempty"`
	Downloaded   bool      `json:"downloaded"`
	LastChecked  time.Time `json:"last_checked,omitempty"`
	SiteUpdated  time.Time `json:"site_updated,omitempty"`
}

type Metadata struct {
	Documents []Document `json:"documents"`
}

type GostParser struct {
	TargetURL    string
	DocsDir      string
	MetadataFile string
	Metadata     *Metadata
	Client       *http.Client
	UsedIDs      map[string]bool
}

func NewGostParser(docsDir, metadataFile string) *GostParser {
	tr := &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true},
	}
	client := &http.Client{
		Transport: tr,
		Timeout:   60 * time.Second,
	}

	return &GostParser{
		TargetURL:    "https://www.gost.ru/portal/gost/home/standarts/InformationSecurity",
		DocsDir:      docsDir,
		MetadataFile: metadataFile,
		Metadata:     &Metadata{Documents: []Document{}},
		Client:       client,
		UsedIDs:      make(map[string]bool),
	}
}

func (p *GostParser) LoadMetadata() error {
	if _, err := os.Stat(p.MetadataFile); os.IsNotExist(err) {
		return nil
	}
	data, err := os.ReadFile(p.MetadataFile)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, p.Metadata); err != nil {
		return err
	}
	// Восстанавливаем UsedIDs из существующих документов
	for _, doc := range p.Metadata.Documents {
		p.UsedIDs[doc.SourceID] = true
	}
	return nil
}

func (p *GostParser) SaveMetadata() error {
	data, err := json.MarshalIndent(p.Metadata, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(p.MetadataFile, data, 0644)
}

func (p *GostParser) doGet(url string) (*http.Response, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
	req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
	req.Header.Set("Accept-Language", "ru-RU,ru;q=0.9")
	req.Header.Set("Referer", "https://www.gost.ru/")
	return p.Client.Do(req)
}

// cleanText очищает текст от лишних пробелов и символов
func cleanText(s string) string {
	s = strings.ReplaceAll(s, "", "")
	s = strings.ReplaceAll(s, "\x00", "")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\t", " ")
	s = strings.Join(strings.Fields(s), " ")
	return strings.TrimSpace(s)
}

// NormalizeGostNumber нормализует номер ГОСТа для использования в source_id
func NormalizeGostNumber(num string) string {
	num = strings.TrimSpace(num)
	// Заменяем точки на дефисы
	num = strings.ReplaceAll(num, ".", "-")
	// Убираем лишние пробелы
	num = strings.Join(strings.Fields(num), " ")
	return num
}

// ExtractYear извлекает год из номера ГОСТа (последние 4 цифры)
func ExtractYear(num string) string {
	re := regexp.MustCompile(`(\d{4})\s*$`)
	matches := re.FindStringSubmatch(num)
	if len(matches) > 1 {
		return matches[1]
	}
	return ""
}

// GenerateGostSourceID создаёт source_id для ГОСТа
func GenerateGostSourceID(form, number string) string {
	form = strings.ToLower(strings.TrimSpace(form))
		number = NormalizeGostNumber(number)

		// Убираем пробелы и заменяем на дефисы
		number = strings.ReplaceAll(number, " ", "-")

		// Формируем ID
		parts := []string{}
		if form != "" {
			// Заменяем "гост р" на "gost-r", "гост" на "gost", "р" на "r"
			form = strings.ReplaceAll(form, " ", "-")
				parts = append(parts, form)
		}
		if number != "" {
			parts = append(parts, number)
		}

		id := strings.Join(parts, "-")
		// Убираем повторяющиеся дефисы
		re := regexp.MustCompile(`-+`)
		id = re.ReplaceAllString(id, "-")
		id = strings.Trim(id, "-")

		return id
}

// ExtractCategories извлекает категории из названия ГОСТа
func ExtractCategories(title string) []string {
	s := strings.ToLower(title)
	categories := []string{}

	categoryMap := []struct{ keywords []string; category string }{
		{[]string{"криптографическая защита", "криптографических алгоритмов", "криптографические алгоритмы"}, "криптография"},
		{[]string{"электронной цифровой подписи", "электронная цифровая подпись", "электронной подписи"}, "ЭЦП"},
		{[]string{"хэширование", "функция хэширования"}, "хэширование"},
		{[]string{"блочные шифры", "блочного шифра", "блочного шифрования"}, "шифрование"},
		{[]string{"биометрическая", "биометрических"}, "биометрия"},
		{[]string{"виртуализация", "виртуализации"}, "виртуализация"},
		{[]string{"компьютерными инцидентами", "компьютерные инциденты", "компьютерных инцидентов"}, "инциденты"},
		{[]string{"идентификация и аутентификация", "идентификации и аутентификации"}, "аутентификация"},
		{[]string{"беспроводных", "wireless"}, "беспроводные сети"},
		{[]string{"tls"}, "TLS"},
		{[]string{"ipsec", "протокол безопасности сетевого уровня"}, "IPsec"},
		{[]string{"платежных", "платежной карты", "pin"}, "платежные системы"},
		{[]string{"ключей", "ключевой", "контейнер хранения ключей"}, "управление ключами"},
		{[]string{"несанкционированного доступа", "защита от несанкционированного"}, "НСД"},
		{[]string{"электромагнитных", "побочных электромагнитных"}, "ПЭМИН"},
		{[]string{"уязвимост", "уязвимости"}, "уязвимости"},
		{[]string{"безопасного программного обеспечения", "безопасной разработки"}, "безопасная разработка"},
		{[]string{"сети связи", "электросвязи"}, "сети связи"},
		{[]string{"автоматизированных систем", "автоматизированные системы"}, "АС"},
		{[]string{"информационных систем", "информационная система"}, "ИС"},
	}

	for _, item := range categoryMap {
		for _, keyword := range item.keywords {
			if strings.Contains(s, keyword) {
				found := false
				for _, cat := range categories {
					if cat == item.category {
						found = true
						break
					}
				}
				if !found {
					categories = append(categories, item.category)
				}
				break
			}
		}
	}

	if len(categories) == 0 {
		categories = append(categories, "ГОСТ ИБ")
	}

	return categories
}

// ParseGosts парсит таблицу со стандартами
func (p *GostParser) ParseGosts() ([]Document, error) {
	log.Printf("Парсинг страницы: %s", p.TargetURL)

	resp, err := p.doGet(p.TargetURL)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return nil, err
	}

	var gosts []Document

	// Ищем все строки таблицы
	doc.Find("table tbody tr").Each(func(i int, s *goquery.Selection) {
		cells := s.Find("td")
		if cells.Length() < 4 {
			return
		}

		// Извлекаем данные из ячеек
		titleCell := cleanText(cells.Eq(1).Text())
		formCell := cleanText(cells.Eq(2).Text())
			numberCell := cells.Eq(3)

			// Извлекаем номер и ссылку на PDF
			link := numberCell.Find("a").First()
			pdfURL, hasHref := link.Attr("href")
			numberText := cleanText(link.Text())

			// Если нет ссылки или номера - пропускаем
			if !hasHref || pdfURL == "" || numberText == "" {
				return
			}

			// Если нет названия - пропускаем
			if titleCell == "" {
				return
			}

			// Нормализуем номер
			normalizedNumber := NormalizeGostNumber(numberText)
			year := ExtractYear(normalizedNumber)

			// Формируем source_id
			sourceID := GenerateGostSourceID(formCell, normalizedNumber)
			if sourceID == "" {
				return
			}

			// Формируем полное название
			fullName := fmt.Sprintf("%s %s %s", formCell, titleCell, normalizedNumber)
			fullName = cleanText(fullName)

			// Определяем doc_type
			docType := formCell
			if docType == "" {
				docType = "ГОСТ"
			}

			// Формируем документ
			gost := Document{
				SourceID:    sourceID,
				SourceName:  fullName,
				ShortName:   fmt.Sprintf("%s %s %s", formCell, titleCell, normalizedNumber),
					Issuer:      "Росстандарт",
					IssuerCode:  "gost",
					DocType:     docType,
					DocNumber:   normalizedNumber,
					DocDate:     year,
	IsOutdated:  false,
	Status:      "действующий",
	Categories:  ExtractCategories(titleCell),
					URL:         pdfURL,
					LastChecked: time.Now(),
			}

			gosts = append(gosts, gost)
	})

	log.Printf("Найдено %d стандартов", len(gosts))
	return gosts, nil
}

// ResolveSourceID разрешает коллизии source_id
func (p *GostParser) ResolveSourceID(baseID string, url string) string {
	if !p.UsedIDs[baseID] {
		p.UsedIDs[baseID] = true
		return baseID
	}
	// Если коллизия - добавляем хеш URL
	h := sha256.Sum256([]byte(url))
	suffix := hex.EncodeToString(h[:])[:6]
	resolved := fmt.Sprintf("%s-%s", baseID, suffix)
	p.UsedIDs[resolved] = true
	return resolved
}

func (p *GostParser) downloadFile(url, destPath string) error {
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

func (p *GostParser) downloadFileWithRetry(url, destPath string) error {
	maxRetries := 3
	for i := 0; i < maxRetries; i++ {
		err := p.downloadFile(url, destPath)
		if err == nil {
			return nil
		}
		log.Printf("  ⚠ Ошибка скачивания (попытка %d/%d): %v", i+1, maxRetries, err)
		if i < maxRetries-1 {
			time.Sleep(time.Duration(i+1) * 2 * time.Second)
		}
	}
	return fmt.Errorf("не удалось скачать после %d попыток", maxRetries)
}

func hashFile(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func (p *GostParser) ProcessAllGosts() error {
	if err := p.LoadMetadata(); err != nil {
		return fmt.Errorf("ошибка загрузки метаданных: %v", err)
	}

	gosts, err := p.ParseGosts()
	if err != nil {
		return err
	}

	savedCount := 0
	skippedCount := 0

	for _, gost := range gosts {
		// Разрешаем коллизии source_id
		sourceID := p.ResolveSourceID(gost.SourceID, gost.URL)
		gost.SourceID = sourceID

		// Проверяем, есть ли уже в метаданных
		found := false
		for i := range p.Metadata.Documents {
			if p.Metadata.Documents[i].SourceID == sourceID {
				found = true
				log.Printf("○ Уже в метаданных: %s", sourceID)
				skippedCount++
				break
			}
		}
		if found {
			continue
		}

		log.Printf("→ Обработка: %s %s", gost.DocType, gost.DocNumber)

		// Формируем имя файла
		filename := sourceID + ".pdf"
		localPath := filepath.Join(p.DocsDir, filename)
		gost.LocalPath = localPath

		// Скачиваем PDF
		if _, err := os.Stat(localPath); err != nil {
			log.Printf("  ↓ Скачивание: %s", filename)
			if err := p.downloadFileWithRetry(gost.URL, localPath); err != nil {
				log.Printf("  ✗ Ошибка скачивания: %v", err)
				continue
			}
		} else {
			log.Printf("  ○ Файл уже существует")
		}

		// Вычисляем хеш
		hash, _ := hashFile(localPath)
		gost.Hash = hash
		gost.Downloaded = true

		// Добавляем в метаданные
		p.Metadata.Documents = append(p.Metadata.Documents, gost)

		// Сохраняем после каждого документа
		if err := p.SaveMetadata(); err != nil {
			log.Printf("  ⚠ Ошибка сохранения метаданных: %v", err)
		}

		savedCount++
		time.Sleep(300 * time.Millisecond)
	}

	log.Printf("\nИтого: добавлено %d, пропущено %d", savedCount, skippedCount)
	return nil
}

func (p *GostParser) RunPythonScript(scriptPath string) error {
	currentDir, err := os.Getwd()
	if err != nil {
		return err
	}
	rootDir := filepath.Join(currentDir, "..")
	fullPath := filepath.Join(rootDir, scriptPath)

	if _, err := os.Stat(fullPath); os.IsNotExist(err) {
		return fmt.Errorf("скрипт не найден: %s", fullPath)
	}

	log.Printf("\n=== Запуск Python-скрипта: %s ===", scriptPath)
	cmd := exec.Command("python3", scriptPath)
	cmd.Dir = rootDir
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func main() {
	currentDir, _ := os.Getwd()
	docsDir := filepath.Join(currentDir, "..", "legal_docs")
	metadataFile := filepath.Join(currentDir, "metadata.json")

	if err := os.MkdirAll(docsDir, 0755); err != nil {
		log.Fatalf("Ошибка создания директории: %v", err)
	}

	parser := NewGostParser(docsDir, metadataFile)

	log.Println("=== Начало обработки ГОСТов по ИБ ===")
	if err := parser.ProcessAllGosts(); err != nil {
		log.Fatalf("Ошибка обработки: %v", err)
	}

	if err := parser.RunPythonScript("ingest.py"); err != nil {
		log.Printf("Предупреждение: %v", err)
	}

	log.Println("=== Готово! ===")
}
