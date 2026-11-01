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

type OutdatedDoc struct {
	SourceID     string `json:"source_id"`
	Reason       string `json:"reason"`
	SupersededBy string `json:"superseded_by"`
	OutdatedDate string `json:"outdated_date"`
}

type Outdated struct {
	Outdated []OutdatedDoc `json:"outdated"`
}

type Parser struct {
	BaseURL      string
	DocsDir      string
	MetadataFile string
	OutdatedFile string
	Metadata     *Metadata
	Outdated     *Outdated
	Client       *http.Client
	// Отслеживаем использованные source_id для разрешения коллизий
	usedSourceIDs map[string]int
}

func NewParser(docsDir, metadataFile string) *Parser {
	tr := &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true},
	}
	client := &http.Client{
		Transport: tr,
		Timeout:   60 * time.Second,
	}

	return &Parser{
		BaseURL:       "https://fstec.ru",
		DocsDir:       docsDir,
		MetadataFile:  metadataFile,
		OutdatedFile:  "outdated.json",
		Metadata:      &Metadata{Documents: []Document{}},
		Outdated:      &Outdated{Outdated: []OutdatedDoc{}},
		Client:        client,
		usedSourceIDs: make(map[string]int),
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
	if err := json.Unmarshal(data, p.Metadata); err != nil {
		return err
	}
	// Восстанавливаем usedSourceIDs из загруженных документов
	for _, doc := range p.Metadata.Documents {
		p.usedSourceIDs[doc.SourceID]++
	}
	return nil
}

func (p *Parser) SaveMetadata() error {
	data, err := json.MarshalIndent(p.Metadata, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(p.MetadataFile, data, 0644)
}

func (p *Parser) LoadOutdated() error {
	if _, err := os.Stat(p.OutdatedFile); os.IsNotExist(err) {
		return nil
	}
	data, err := os.ReadFile(p.OutdatedFile)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, p.Outdated)
}

func (p *Parser) doGet(url string) (*http.Response, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
	req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
	req.Header.Set("Accept-Language", "ru-RU,ru;q=0.9")
	req.Header.Set("Referer", "https://fstec.ru/")
	return p.Client.Do(req)
}

func cleanText(s string) string {
	s = strings.ReplaceAll(s, "", "")
	s = strings.ReplaceAll(s, "\x00", "")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\t", " ")
	re := regexp.MustCompile(`[<>:"/\\|?*\x00-\x1F]`)
	s = re.ReplaceAllString(s, " ")
	s = strings.Join(strings.Fields(s), " ")
	return strings.TrimSpace(s)
}

// isInfoOrLetterType определяет, является ли тип документа информационным сообщением/письмом
// Для таких документов "номер" — это служебный код подразделения (240/XX/YYYY), а не номер документа
func isInfoOrLetterType(docType string) bool {
	return docType == "info" || docType == "letter"
}

// GenerateSourceID создаёт короткий идентификатор
// ВАЖНО: для информационных сообщений и писем номер игнорируется, используется дата
func GenerateSourceID(title string, docDate string) string {
	s := cleanText(title)
	s = strings.ToLower(s)

	issuer := "fstek"
	if strings.Contains(s, "закон российской федерации") || strings.Contains(s, "закон рф") || strings.Contains(s, "кодекс российской федерации") {
		issuer = "rf"
	} else if strings.Contains(s, "федеральный закон") {
		issuer = "rf"
	} else if strings.Contains(s, "указ президента") {
		issuer = "president"
	} else if strings.Contains(s, "постановление правительства") {
		issuer = "government"
	}

	docType := "doc"
	if strings.Contains(s, "федеральный закон") {
		docType = "fz"
	} else if strings.Contains(s, "закон российской федерации") || strings.Contains(s, "закон рф") {
		docType = "law"
	} else if strings.Contains(s, "указ президента") {
		docType = "ukaz"
	} else if strings.Contains(s, "постановление правительства") {
		docType = "decree"
	} else if strings.Contains(s, "приказ") {
		docType = "order"
	} else if strings.Contains(s, "информационное сообщение") {
		docType = "info"
	} else if strings.Contains(s, "информационное письмо") {
		docType = "letter"
	} else if strings.Contains(s, "методический документ") || strings.Contains(s, "методика") {
		docType = "method"
	} else if strings.Contains(s, "рекомендации") {
		docType = "recommend"
	} else if strings.Contains(s, "базовая модель") {
		docType = "model"
	} else if strings.Contains(s, "требования") {
		docType = "requirements"
	} else if strings.Contains(s, "порядок") {
		docType = "procedure"
	} else if strings.Contains(s, "перечень") {
		docType = "list"
	} else if strings.Contains(s, "руководящий документ") {
		docType = "rd"
	}

	docNumber := ""
	// Для информационных сообщений и писем НОМЕР НЕ ИЗВЛЕКАЕМ — это служебный код 240/XX/YYYY
	if !isInfoOrLetterType(docType) {
		patterns := []string{
			`n\s+([\d\-a-z/]+)`,
			`№\s*([\d\-a-z/]+)`,
			`(\d+-фз)`,
		}
		for _, pattern := range patterns {
			re := regexp.MustCompile(pattern)
			matches := re.FindStringSubmatch(s)
			if len(matches) > 1 {
				docNumber = strings.ReplaceAll(matches[1], "/", "-")
				break
			}
		}
	}

	if docNumber != "" {
		return fmt.Sprintf("%s-%s-%s", issuer, docType, docNumber)
	} else if docDate != "" {
		dateClean := strings.ReplaceAll(docDate, "-", "_")
		return fmt.Sprintf("%s-%s-%s", issuer, docType, dateClean)
	}

	h := sha256.Sum256([]byte(title))
	return fmt.Sprintf("%s-%s-%s", issuer, docType, hex.EncodeToString(h[:])[:8])
}

// ResolveSourceID добавляет короткий хеш URL к source_id, если он уже используется
func (p *Parser) ResolveSourceID(baseID string, url string) string {
	if p.usedSourceIDs[baseID] == 0 {
		p.usedSourceIDs[baseID] = 1
		return baseID
	}
	// Коллизия — добавляем хеш URL
	h := sha256.Sum256([]byte(url))
	suffix := hex.EncodeToString(h[:])[:6]
	resolved := fmt.Sprintf("%s-%s", baseID, suffix)
	p.usedSourceIDs[resolved] = 1
	return resolved
}

func ExtractIssuer(title string) (string, string) {
	s := strings.ToLower(title)
	if strings.Contains(s, "закон российской федерации") || strings.Contains(s, "закон рф") || strings.Contains(s, "кодекс российской федерации") {
		return "Российская Федерация", "rf"
	}
	if strings.Contains(s, "федеральный закон") {
		return "Российская Федерация", "rf"
	}
	if strings.Contains(s, "указ президента") {
		return "Президент РФ", "president"
	}
	if strings.Contains(s, "постановление правительства") {
		return "Правительство РФ", "government"
	}
	if strings.Contains(s, "фстэк") {
		return "ФСТЭК России", "fstek"
	}
	return "ФСТЭК России", "fstek"
}

func ExtractDocType(title string) string {
	s := strings.ToLower(title)
	if strings.Contains(s, "федеральный закон") {
		return "ФЗ"
	}
	if strings.Contains(s, "закон российской федерации") || strings.Contains(s, "закон рф") {
		return "Закон РФ"
	}
	if strings.Contains(s, "указ президента") {
		return "Указ"
	}
	if strings.Contains(s, "постановление правительства") {
		return "Постановление"
	}
	if strings.Contains(s, "приказ") {
		return "Приказ"
	}
	if strings.Contains(s, "информационное сообщение") {
		return "Информационное сообщение"
	}
	if strings.Contains(s, "информационное письмо") {
		return "Информационное письмо"
	}
	if strings.Contains(s, "методический документ") || strings.Contains(s, "методика") {
		return "Методический документ"
	}
	if strings.Contains(s, "рекомендации") {
		return "Рекомендации"
	}
	if strings.Contains(s, "базовая модель") {
		return "Базовая модель"
	}
	if strings.Contains(s, "требования") {
		return "Требования"
	}
	if strings.Contains(s, "порядок") {
		return "Порядок"
	}
	if strings.Contains(s, "перечень") {
		return "Перечень"
	}
	if strings.Contains(s, "руководящий документ") {
		return "РД"
	}
	return "Документ"
}

func ExtractDocNumber(title string) string {
	// Для информационных сообщений и писем номер не извлекаем
	s := strings.ToLower(title)
	if strings.Contains(s, "информационное сообщение") || strings.Contains(s, "информационное письмо") {
		return ""
	}
	patterns := []string{
		`(?i)N\s+([\d\-A-Za-z/]+)`,
		`(?i)№\s*([\d\-A-Za-z/]+)`,
		`(?i)(\d+-фз)`,
	}
	for _, pattern := range patterns {
		re := regexp.MustCompile(pattern)
		matches := re.FindStringSubmatch(title)
		if len(matches) > 1 {
			return matches[1]
		}
	}
	return ""
}

func ExtractDocDate(title string) string {
	re := regexp.MustCompile(`от\s+(\d{1,2})\s+(\w+)\s+(\d{4})`)
	matches := re.FindStringSubmatch(title)
	if len(matches) == 4 {
		monthMap := map[string]string{
			"января": "01", "февраля": "02", "марта": "03", "апреля": "04",
			"мая": "05", "июня": "06", "июля": "07", "августа": "08",
			"сентября": "09", "октября": "10", "ноября": "11", "декабря": "12",
		}
		if month, ok := monthMap[strings.ToLower(matches[2])]; ok {
			return fmt.Sprintf("%s-%s-%02s", matches[3], month, matches[1])
		}
	}
	return ""
}

func ExtractCategories(title string) []string {
	s := strings.ToLower(title)
	categories := []string{}

	categoryMap := []struct{ keywords []string; category string }{
		{[]string{"персональных данных", "персональные данные", "персональными данными"}, "персональные данные"},
		{[]string{"критической информационной инфраструктуры", "критической информационной инфраструктур", "объектов критической информационной инфраструктуры", "значимых объектов критической информационной инфраструктуры"}, "КИИ"},
		{[]string{"государственной тайне", "государственную тайну", "государственная тайна", "государственной тайны", "сведения, составляющие государственную тайну"}, "государственная тайна"},
		{[]string{"лицензировани", "лицензи", "лицензионн"}, "лицензирование"},
		{[]string{"сертификаци"}, "сертификация"},
		{[]string{"экспортного контроля", "экспортный контроль"}, "экспортный контроль"},
		{[]string{"межсетевых экран", "межсетевой экран"}, "СЗИ"},
		{[]string{"антивирусн"}, "СЗИ"},
		{[]string{"средств защиты информации", "средства защиты информации"}, "СЗИ"},
		{[]string{"государственных информационных систем", "государственная информационная система"}, "ГИС"},
		{[]string{"информационных систем", "информационная система"}, "ИС"},
		{[]string{"технической защит", "техническая защит"}, "ТЗИ"},
		{[]string{"защите информации", "защиты информации", "защита информации"}, "ТЗИ"},
		{[]string{"угроз безопасности", "угрозы безопасности"}, "угрозы"},
		{[]string{"базовая модель угроз", "базовой модели угроз"}, "модель угроз"},
		{[]string{"уязвимост"}, "уязвимости"},
		{[]string{"аттестац"}, "аттестация"},
		{[]string{"методика оценки", "методики оценки"}, "методика оценки"},
		{[]string{"противодействию коррупции", "противодействия коррупции"}, "противодействие коррупции"},
		{[]string{"кадров", "кадры"}, "кадры"},
		{[]string{"профилактик"}, "профилактика нарушений"},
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
		categories = append(categories, "общее")
	}

	return categories
}

func (p *Parser) fetchDocumentPage(url string) (string, time.Time, error) {
	resp, err := p.doGet(url)
	if err != nil {
		return "", time.Time{}, err
	}
	defer resp.Body.Close()

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return "", time.Time{}, err
	}

	pdfURL := ""
	doc.Find("a[href$='.pdf'], a[href*='.pdf']").Each(func(i int, s *goquery.Selection) {
		if href, exists := s.Attr("href"); exists && strings.Contains(href, ".pdf") {
			pdfURL = href
			if !strings.HasPrefix(pdfURL, "http") {
				pdfURL = p.BaseURL + pdfURL
			}
		}
	})

	htmlDate := time.Time{}
	doc.Find("time").Each(func(i int, s *goquery.Selection) {
		text := strings.TrimSpace(s.Text())
		if strings.Contains(text, "Создано:") {
			re := regexp.MustCompile(`Создано:\s*(\d{2}\.\d{2}\.\d{4})`)
			matches := re.FindStringSubmatch(text)
			if len(matches) > 1 {
				if t, err := time.Parse("02.01.2006", matches[1]); err == nil {
					htmlDate = t
				}
			}
		} else if strings.Contains(text, "Обновлено:") && htmlDate.IsZero() {
			re := regexp.MustCompile(`Обновлено:\s*(\d{2}\.\d{2}\.\d{4})`)
			matches := re.FindStringSubmatch(text)
			if len(matches) > 1 {
				if t, err := time.Parse("02.01.2006", matches[1]); err == nil {
					htmlDate = t
				}
			}
		}
	})

	return pdfURL, htmlDate, nil
}

func (p *Parser) downloadFileWithRetry(url, destPath string) error {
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

func (p *Parser) ProcessAllDocuments() error {
	targetURL := p.BaseURL + "/tekhnicheskaya-zashchita-informatsii/dokumenty-tzi"
	log.Printf("Парсинг страницы: %s", targetURL)

	if err := p.LoadMetadata(); err != nil {
		log.Printf("Не удалось загрузить метаданные: %v", err)
	}
	if err := p.LoadOutdated(); err != nil {
		log.Printf("Не удалось загрузить outdated.json: %v", err)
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

	// Расширенные исключения (добавлены разные падежи)
	excludeKeywords := []string{
		"доклад", "ежегодный план", "план инспекционного контроля",
		"информацию о результатах", "информация о результатах",
		"выписка из", "результаты мониторинга", "план проведения",
	}

	savedCount, skippedCount := 0, 0

	doc.Find(".mwall-item").Each(func(i int, s *goquery.Selection) {
		shortTitle := cleanText(s.Find(".mwall-title a").Text())
		desc := cleanText(s.Find(".mwall-desc").Text())
		href, exists := s.Find(".mwall-title a").Attr("href")

		if !exists || shortTitle == "" {
			return
		}

		fullURL := p.BaseURL + href
		fullName := shortTitle
		if desc != "" {
			fullName = shortTitle + ". " + desc
		}

		titleLower := strings.ToLower(fullName)
		for _, kw := range excludeKeywords {
			if strings.Contains(titleLower, kw) {
				log.Printf("⊘ Исключено: %s", shortTitle)
				return
			}
		}

		docDateStr := ExtractDocDate(shortTitle)

		pdfURL, htmlDate, err := p.fetchDocumentPage(fullURL)
		if err != nil {
			log.Printf("  ⚠ Ошибка чтения страницы %s: %v", shortTitle, err)
			return
		}

		if docDateStr == "" && !htmlDate.IsZero() {
			docDateStr = htmlDate.Format("2006-01-02")
		}

		// Генерируем базовый source_id (без учёта коллизий)
		baseID := GenerateSourceID(shortTitle, docDateStr)
		// Разрешаем коллизии через хеш URL
		sourceID := p.ResolveSourceID(baseID, fullURL)

		// Проверяем, есть ли уже в метаданных
		for _, existing := range p.Metadata.Documents {
			if existing.SourceID == sourceID {
				log.Printf("○ Уже в метаданных: %s", sourceID)
				skippedCount++
				return
			}
		}

		log.Printf("→ Обработка: %s (id: %s)", shortTitle, sourceID)

		if pdfURL == "" {
			log.Printf("  ⊘ PDF не найден на странице")
			return
		}

		filename := sourceID + ".pdf"
		localPath := filepath.Join(p.DocsDir, filename)

		if _, err := os.Stat(localPath); err != nil {
			log.Printf("  ↓ Скачивание: %s", filename)
			if err := p.downloadFileWithRetry(pdfURL, localPath); err != nil {
				log.Printf("  ✗ Ошибка скачивания: %v", err)
				return
			}
		} else {
			log.Printf("  ○ Файл уже существует")
		}

		hash, _ := hashFile(localPath)
		issuer, issuerCode := ExtractIssuer(fullName)
		supersededBy := p.checkSuperseded(sourceID)
		status := "действующий"
		isOutdated := false
		if supersededBy != nil {
			isOutdated = true
			status = "утратил силу"
		}

		docEntry := Document{
			SourceID: sourceID, SourceName: fullName, ShortName: shortTitle,
			Issuer: issuer, IssuerCode: issuerCode, DocType: ExtractDocType(fullName),
				     DocNumber: ExtractDocNumber(fullName), DocDate: docDateStr,
				     IsOutdated: isOutdated, SupersededBy: supersededBy, Status: status,
				     Categories: ExtractCategories(fullName), URL: fullURL, LocalPath: localPath,
				     Hash: hash, Downloaded: true, LastChecked: time.Now(), SiteUpdated: htmlDate,
		}

		p.Metadata.Documents = append(p.Metadata.Documents, docEntry)
		if err := p.SaveMetadata(); err != nil {
			log.Printf("  ⚠ Ошибка сохранения метаданных: %v", err)
		}
		savedCount++
		time.Sleep(300 * time.Millisecond)
	})

	log.Printf("\nИтого: добавлено %d, пропущено %d", savedCount, skippedCount)
	return nil
}

func (p *Parser) checkSuperseded(sourceID string) *string {
	for _, od := range p.Outdated.Outdated {
		if od.SourceID == sourceID && od.SupersededBy != "" {
			return &od.SupersededBy
		}
	}
	return nil
}

func (p *Parser) RunPythonScript(scriptPath string) error {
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

	parser := NewParser(docsDir, metadataFile)

	log.Println("=== Начало обработки документов ФСТЭК ===")
	if err := parser.ProcessAllDocuments(); err != nil {
		log.Fatalf("Ошибка обработки: %v", err)
	}

	if err := parser.RunPythonScript("ingest.py"); err != nil {
		log.Printf("Предупреждение: %v", err)
	}

	log.Println("=== Готово! ===")
}
