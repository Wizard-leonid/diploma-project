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
	SourceID     string  `json:"source_id"`
	SourceName   string  `json:"source_name"`
	ShortName    string  `json:"short_name"`
	Issuer       string  `json:"issuer"`
	IssuerCode   string  `json:"issuer_code"`
	DocType      string  `json:"doc_type"`
	DocNumber    string  `json:"doc_number"`
	DocDate      string  `json:"doc_date"`
	IsOutdated   bool    `json:"is_outdated"`
	SupersededBy *string `json:"superseded_by"`
	Status       string  `json:"status"`
	// IsInternal помечает документы организации. Поле пишет внутренний
	// модуль, парсеры его не создают, но обязаны сохранить при перезаписи
	// реестра, иначе документ теряет признак внутреннего.
	IsInternal  bool      `json:"is_internal,omitempty"`
	Categories  []string  `json:"categories"`
	URL         string    `json:"url,omitempty"`
	LocalPath   string    `json:"local_path,omitempty"`
	Hash        string    `json:"hash,omitempty"`
	Downloaded  bool      `json:"downloaded"`
	LastChecked time.Time `json:"last_checked,omitempty"`
	SiteUpdated time.Time `json:"site_updated,omitempty"`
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
		TargetURL:    "https://rst.gov.ru/portal/gost/home/standarts/InformationSecurity",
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
	// Пишем во временный файл рядом и переименовываем: при обрыве
	// metadata.json останется прежним, а не обрезанным.
	tmp, err := os.CreateTemp(filepath.Dir(p.MetadataFile), ".metadata-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpName, 0644); err != nil {
		return err
	}
	return os.Rename(tmpName, p.MetadataFile)
}

func (p *GostParser) doGet(url string) (*http.Response, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
	req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
	return p.Client.Do(req)
}

func cleanText(s string) string {
	s = strings.ReplaceAll(s, "\u00A0", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\t", " ")
	s = strings.Join(strings.Fields(s), " ")
	return strings.TrimSpace(s)
}

func GenerateGostSourceID(form, number string) string {
	form = strings.ToLower(strings.TrimSpace(form))
	number = strings.TrimSpace(number)
	number = strings.ReplaceAll(number, ".", "-")
	number = strings.Join(strings.Fields(number), " ")

	sanitize := func(s string) string {
		s = strings.ReplaceAll(s, "/", "-")
		s = strings.ReplaceAll(s, "\\", "-")
		s = strings.ReplaceAll(s, ":", "-")
		s = strings.ReplaceAll(s, "*", "-")
		s = strings.ReplaceAll(s, "?", "-")
		s = strings.ReplaceAll(s, "\"", "-")
		s = strings.ReplaceAll(s, "<", "-")
		s = strings.ReplaceAll(s, ">", "-")
		s = strings.ReplaceAll(s, "|", "-")
		return s
	}

	form = sanitize(form)

	parts := []string{}
	if form != "" {
		switch form {
		case "гост р исо/мэк", "гост р исо-мэк", "гост р исо мэк", "гост-р-исо-мэк":
			form = "gost-r-iso-iec"
		case "гост исо/мэк", "гост исо-мэк", "гост исо мэк", "гост-исо-мэк":
			form = "gost-iso-iec"
		case "гост р исо", "гост р-исо", "гост-р-исо":
			form = "gost-r-iso"
		case "гост исо", "гост-исо":
			form = "gost-iso-iec"
		case "гост р", "гостр", "гост-р":
			form = "gost-r"
		case "гост":
			form = "gost"
		case "р":
			form = "r"
		default:
			form = strings.ReplaceAll(form, " ", "-")
		}
		parts = append(parts, form)
	}
	if number != "" {
		parts = append(parts, number)
	}

	id := strings.Join(parts, "-")
	re := regexp.MustCompile(`-+`)
	id = re.ReplaceAllString(id, "-")
	id = strings.Trim(id, "-")

	if id == "" {
		h := sha256.Sum256([]byte(form + number))
		return "gost-unknown-" + hex.EncodeToString(h[:])[:8]
	}
	return id
}

func ExtractYear(number string) string {
	re := regexp.MustCompile(`(\d{4})\s*$`)
	matches := re.FindStringSubmatch(number)
	if len(matches) > 1 {
		return matches[1]
	}
	return ""
}

func ExtractCategories(title string) []string {
	s := strings.ToLower(title)
	categories := []string{}

	categoryMap := []struct {
		keywords []string
		category string
	}{
		{[]string{"криптографическая защита", "криптографических алгоритмов", "криптографические алгоритмы", "шифрование", "электронной цифровой подписи", "хэширования", "блочных шифров"}, "криптография"},
		{[]string{"беспроводных", "wireless", "ip-сетей", "ip сетей"}, "беспроводные сети"},
		{[]string{"tls", "транспортного уровня"}, "TLS"},
		{[]string{"ipsec", "сетевого уровня"}, "IPsec"},
		{[]string{"платежной карты", "pin", "эмиссии платежных карт"}, "платежные системы"},
		{[]string{"ключей", "ключевой информации", "контейнер хранения ключей"}, "управление ключами"},
		{[]string{"идентификация и аутентификация", "аутентификации"}, "аутентификация"},
		{[]string{"уязвимост", "анализ уязвимостей"}, "уязвимости"},
		{[]string{"безопасного программного обеспечения", "разработки программного"}, "безопасная разработка"},
		{[]string{"сети связи", "электросвязи"}, "сети связи"},
		{[]string{"виртуализации"}, "виртуализация"},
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
		categories = append(categories, "ИБ")
	}
	return categories
}

func (p *GostParser) ParseGosts() error {
	log.Printf("Парсинг страницы: %s", p.TargetURL)

	resp, err := p.doGet(p.TargetURL)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return err
	}

	var gosts []Document

	// Ищем все строки таблицы. Пропускаем первую строку (заголовки), проверяя наличие ссылки в 4 ячейке
	doc.Find("table tbody tr").Each(func(i int, s *goquery.Selection) {
		cells := s.Find("td")
		if cells.Length() < 4 {
			return
		}

		// Извлекаем номер и ссылку из 4 колонки
		numberCell := cells.Eq(3)
		link := numberCell.Find("a").First()
		pdfURL, hasHref := link.Attr("href")
		numberText := cleanText(link.Text())

		// Если это строка заголовков или нет ссылки, пропускаем
		if !hasHref || pdfURL == "" || numberText == "" {
			return
		}

		// Извлекаем данные из остальных колонок
		nameText := cleanText(cells.Eq(1).Text())
		formText := cleanText(cells.Eq(2).Text())

		if nameText == "" {
			return
		}

		normalizedNumber := strings.ReplaceAll(numberText, " ", "")

		// В графе номера иногда приходит «ГОСТ 34.14-2025» целиком.
		// Обозначение уже есть в форме, поэтому префикс срезаем: иначе на
		// один стандарт получаются два идентификатора и файл качается дважды.
		rePrefix := regexp.MustCompile(`(?i)^гост(\s*р)?[\s\-]*`)
		normalizedNumber = rePrefix.ReplaceAllString(normalizedNumber, "")

		if normalizedNumber == "" {
			return
		}

		year := ExtractYear(normalizedNumber)
		sourceID := GenerateGostSourceID(formText, normalizedNumber)

		// Формируем полное название
		fullName := fmt.Sprintf("%s. %s", formText, nameText)

		// Определяем тип документа
		docType := formText
		if docType == "" {
			docType = "Стандарт"
		}

		gost := Document{
			SourceID:   sourceID,
			SourceName: fullName,
			ShortName:  fmt.Sprintf("%s %s", formText, normalizedNumber),
			Issuer:     "Росстандарт",
			IssuerCode: "rosstandart",
			DocType:    docType,
			DocNumber:  normalizedNumber,
			DocDate:    year,
			IsOutdated: false,
			Status:     "действующий",
			Categories: ExtractCategories(nameText),
			URL:        pdfURL,
		}

		gosts = append(gosts, gost)
	})

	log.Printf("Найдено %d стандартов", len(gosts))

	savedCount := 0
	skippedCount := 0

	for _, gost := range gosts {
		if p.UsedIDs[gost.SourceID] {
			log.Printf("○ Уже в метаданных: %s", gost.SourceID)
			skippedCount++
			continue
		}

		log.Printf(" Обработка: %s", gost.ShortName)

		filename := gost.SourceID + ".pdf"
		localPath := filepath.Join(p.DocsDir, filename)
		gost.LocalPath = localPath

		if _, err := os.Stat(localPath); err != nil {
			log.Printf("  ↓ Скачивание: %s", filename)
			if err := p.downloadFileWithRetry(gost.URL, localPath); err != nil {
				log.Printf("  ✗ Ошибка скачивания: %v", err)
				continue
			}
		} else {
			log.Printf("  ○ Файл уже существует")
		}

		hash, _ := hashFile(localPath)
		gost.Hash = hash
		gost.Downloaded = true
		gost.LastChecked = time.Now()

		p.Metadata.Documents = append(p.Metadata.Documents, gost)
		p.UsedIDs[gost.SourceID] = true

		if err := p.SaveMetadata(); err != nil {
			log.Printf("  ⚠ Ошибка сохранения метаданных: %v", err)
		}

		savedCount++
		time.Sleep(300 * time.Millisecond)
	}

	log.Printf("\nИтого: добавлено %d, пропущено %d", savedCount, skippedCount)
	return nil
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

func (p *GostParser) downloadFile(url, destPath string) error {
	// Если ссылка относительная, добавляем домен
	if !strings.HasPrefix(url, "http") {
		url = "https://rst.gov.ru" + url
	}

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
		log.Fatalf("Ошибка создания директории %s: %v", docsDir, err)
	}

	parser := NewGostParser(docsDir, metadataFile)

	log.Println("=== Начало обработки ГОСТов по ИБ ===")
	if err := parser.LoadMetadata(); err != nil {
		log.Printf("Не удалось загрузить метаданные: %v", err)
	}

	if err := parser.ParseGosts(); err != nil {
		log.Fatalf("Ошибка обработки: %v", err)
	}

	//if err := parser.RunPythonScript("ingest.py"); err != nil {
	//	log.Printf("Предупреждение: %v", err)
	//}

	log.Println("=== Готово! ===")
}
