package main

import (
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"flag"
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

type docTypeRule struct {
	keywords []string
	code     string
	human    string
}

// Правила определения типа документа
// Поддерживаются падежи, чтобы надежно находить слово в любом месте предложения
var docTypeRules = []docTypeRule{
	{[]string{"федеральный закон"}, "fz", "ФЗ"},
	{[]string{"закон российской федерации", "закон рф", "кодекс российской федерации"}, "law", "Закон РФ"},
	{[]string{"указ президента"}, "ukaz", "Указ"},
	{[]string{"постановление правительства"}, "decree", "Постановление"},
	{[]string{"правила", "правил", "правилами"}, "rules", "Правила"},
	{[]string{"порядок", "порядка", "порядке", "порядку"}, "procedure", "Порядок"},
	{[]string{"методическ", "методика", "методики", "методике", "методику"}, "method", "Методический документ"},
	{[]string{"перечень", "перечня", "перечне", "перечню"}, "list", "Перечень"},
	{[]string{"требования", "требований", "требование", "требованиям", "требованиями"}, "requirements", "Требования"},
	{[]string{"рекомендации", "рекомендаций", "рекомендациям", "рекомендациями"}, "recommend", "Рекомендации"},
	{[]string{"базовая модель", "базовой модели", "базовую модель", "базовою моделью"}, "model", "Базовая модель"},
	{[]string{"приказ", "приказа", "приказом", "приказу", "приказы"}, "order", "Приказ"},
	{[]string{"информационное сообщение", "информационного сообщения", "информационному сообщению"}, "info", "Информационное сообщение"},
	{[]string{"информационное письмо", "информационного письма", "информационному письму"}, "letter", "Информационное письмо"},
	{[]string{"руководящий документ", "руководящего документа", "рд "}, "rd", "РД"},
}

// DetermineDocType определяет тип документа по первому ключевому слову
// в заголовке. Побеждает слово, которое встречается раньше остальных.
func DetermineDocType(title string) (string, string) {
	s := strings.ToLower(title)

	bestIndex := len(s) + 1
	bestCode := "doc"
	bestHuman := "Документ"

	for _, rule := range docTypeRules {
		for _, kw := range rule.keywords {
			idx := strings.Index(s, kw)
			// Если слово найдено и его позиция меньше (ближе к началу), чем у текущего лидера
			if idx != -1 && idx < bestIndex {
				bestIndex = idx
				bestCode = rule.code
				bestHuman = rule.human
			}
		}
	}

	return bestCode, bestHuman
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
func isInfoOrLetterType(docType string) bool {
	return docType == "info" || docType == "letter"
}

// Служебные материалы ФСТЭК: отчёты, планы проверок, результаты мониторинга,
// декларации и подобное. Для консультанта они бесполезны, в базу их не берём.
//
// Проверяем группами слов: документ считается лишним, если в названии есть
// все слова группы.
var junkKeywordGroups = [][]string{
	{"отчет"},
	{"отчёт"},
	{"доклад"},
	{"обзор", "правоприменительн"},
	{"программ", "профилактик"},
	{"ежегодный план"},
	{"план инспекционного контроля"},
	{"план проведения"},
	{"план работы"},
	{"план мероприятий"},
	{"план-график"},
	{"информация о результатах"},
	{"информацию о результатах"},
	{"результаты мониторинга"},
	{"результаты деятельности"},
	{"публичная декларация"},
	{"декларация целей"},
	{"сведения о доходах"},
	{"ваканси"},
}

// Информационные сообщения, письма и перечни обычно не содержат нормативных
// требований: это новости об истекающих сертификатах и уязвимостях либо
// справочные списки. В базу их не включаем.
var junkDocTypes = []string{
	"информационное сообщение",
	"информационное письмо",
	"сводный информационный документ",
	"перечень",
}

// isUsefulInfoMessage отличает методические разъяснения от новостей.
// Разъяснения нужны консультанту, новости нет. Содержательные сообщения
// ФСТЭК имеют номер вида 240/22/879, по нему их и узнаём.
func isUsefulInfoMessage(title string) bool {
	t := strings.ToLower(title)
	if !strings.Contains(t, "информационное сообщение") &&
		!strings.Contains(t, "информационного сообщения") {
		return false
	}
	if strings.Contains(t, "сертификат") {
		return false
	}
	return strings.Contains(t, "240/")
}

// junkReason объясняет, почему документ не нужен консультанту.
// Пустая строка означает «документ нужен, качаем».
func junkReason(title, docType string) string {
	t := strings.ToLower(title)
	d := strings.ToLower(docType)

	// Исключение из исключения: содержательные информационные сообщения
	// (методические разъяснения, порядок представления сведений) в базе нужны.
	if isUsefulInfoMessage(t) {
		return ""
	}

	for _, tp := range junkDocTypes {
		if strings.Contains(d, tp) {
			return "тип: " + tp
		}
	}

	for _, group := range junkKeywordGroups {
		found := true
		for _, kw := range group {
			if !strings.Contains(t, kw) {
				found = false
				break
			}
		}
		if found {
			return "в названии: «" + strings.Join(group, " + ") + "»"
		}
	}

	return ""
}

// GenerateSourceID создаёт короткий идентификатор.
// Для информационных сообщений и писем номер не используется, берётся дата.
// Сейчас такие документы отсеиваются в junkReason, но правило оставляем:
// GenerateSourceID может понадобиться, если фильтр поменяется.
func GenerateSourceID(title string, docDate string) string {
	s := cleanText(title)
	s = strings.ToLower(s)

	docTypeCode, _ := DetermineDocType(s)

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

	docNumber := ""
	// Информационным сообщениям с номером 240/xx/yyy берём этот номер:
	// так идентификатор остаётся узнаваемым, а совпадение дат не мешает.
	if isInfoOrLetterType(docTypeCode) {
		// Номер берём из исходного названия: cleanText заменяет косые черты
		// на пробелы, поэтому в s шаблон 240/xx/yyy уже не найти.
		re := regexp.MustCompile(`240/(\d+)/(\d+)`)
		if m := re.FindStringSubmatch(title); len(m) > 2 {
			docNumber = "240-" + m[1] + "-" + m[2]
		}
	}
	// Для остальных информационных сообщений и писем используем дату
	if docNumber == "" && !isInfoOrLetterType(docTypeCode) {
		patterns := []string{
			`n\s+([\d\-a-zа-яё/]+)`,
			`№\s*([\d\-a-zа-яё/]+)`,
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
		// Если тип документа уже указывает на закон, убираем суффикс "фз" из номера
		if docTypeCode == "fz" || docTypeCode == "law" {
			lowerNum := strings.ToLower(docNumber)
			lowerNum = strings.TrimSuffix(lowerNum, "-фз")
			lowerNum = strings.TrimSuffix(lowerNum, "фз")
			docNumber = lowerNum
		}
		return fmt.Sprintf("%s-%s-%s", issuer, docTypeCode, docNumber)
	} else if docDate != "" {
		dateClean := strings.ReplaceAll(docDate, "-", "_")
		return fmt.Sprintf("%s-%s-%s", issuer, docTypeCode, dateClean)
	}

	h := sha256.Sum256([]byte(title))
	return fmt.Sprintf("%s-%s-%s", issuer, docTypeCode, hex.EncodeToString(h[:])[:8])
}

// ResolveSourceID разрешает коллизии source_id с учётом даты документа
// Приоритет:
// 1. Если baseID свободен - используем его
// 2. Если занят документом с другой датой - добавляем дату
// 3. Если занят документом с такой же датой - добавляем короткий хеш URL
// Как правило 2 и 3 случаи актуальны для информ. сообщений
func (p *Parser) ResolveSourceID(baseID string, docDate string, url string) string {
	if p.usedSourceIDs[baseID] == 0 {
		p.usedSourceIDs[baseID] = 1
		return baseID
	}

	// Ищем существующий документ с таким baseID
	for _, existing := range p.Metadata.Documents {
		if existing.SourceID == baseID {
			// Нашли - сравниваем даты
			if docDate != "" && existing.DocDate != docDate {
				// Даты разные - добавляем дату как суффикс (читабельнее, чем хеш)
				dateSuffix := strings.ReplaceAll(docDate, "-", "_")
				resolved := fmt.Sprintf("%s_%s", baseID, dateSuffix)
				// На всякий случай проверяем, что новый ID тоже свободен
				for p.usedSourceIDs[resolved] > 0 {
					resolved = resolved + "_2"
				}
				p.usedSourceIDs[resolved] = 1
				return resolved
			}
			// Даты совпадают (или пустые) - переходим к хешу URL
			break
		}
	}

	// Даты совпадают - добавляем короткий хеш URL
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
	_, docTypeHuman := DetermineDocType(title)
	return docTypeHuman
}

func ExtractDocNumber(title string) string {
	// Для информационных сообщений и писем номер не извлекаем
	s := strings.ToLower(title)
	if strings.Contains(s, "информационное сообщение") || strings.Contains(s, "информационное письмо") {
		return ""
	}
	patterns := []string{
		`(?i)N\s+([\d\-A-Za-zА-ЯЁ/]+)`,
		`(?i)№\s*([\d\-A-Za-zА-ЯЁ/]+)`,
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

	categoryMap := []struct {
		keywords []string
		category string
	}{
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

	savedCount, skippedCount, junkCount := 0, 0, 0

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

		// Отсекаем отчёты, планы и прочую не нормативную информацию
		if reason := junkReason(fullName, ExtractDocType(fullName)); reason != "" {
			log.Printf("⊘ Пропущено (%s): %s", reason, shortTitle)
			junkCount++
			return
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

		// Генерируем базовый source_id
		baseID := GenerateSourceID(shortTitle, docDateStr)

		sourceID := p.ResolveSourceID(baseID, docDateStr, fullURL)

		if pdfURL == "" {
			log.Printf("  ⊘ PDF не найден на странице")
			return
		}

		// Проверяем, есть ли уже в метаданных документ с таким baseID
		var existingDoc *Document
		for i := range p.Metadata.Documents {
			if p.Metadata.Documents[i].SourceID == baseID {
				existingDoc = &p.Metadata.Documents[i]
				break
			}
		}

		var localPath string
		var hash string

		if existingDoc != nil {
			// Документ с таким baseID уже есть в метаданных
			if existingDoc.URL == fullURL {
				log.Printf("○ Уже в метаданных (полное совпадение URL): %s", baseID)
				skippedCount++
				return
			}

			log.Printf(" Обработка: %s (id: %s) - проверка на дубликат по хешу", shortTitle, baseID)

			if pdfURL == "" {
				log.Printf("  ⊘ PDF не найден на странице")
				return
			}

			// Скачиваем во временный файл для проверки хеша
			tempPath := filepath.Join(p.DocsDir, "temp_check_"+baseID+".pdf")
			err := p.downloadFileWithRetry(pdfURL, tempPath)
			if err != nil {
				log.Printf("  ⚠ Ошибка скачивания для проверки хеша: %v. Пропускаем.", err)
				os.Remove(tempPath)
				skippedCount++
				return
			}

			newHash, err := hashFile(tempPath)
			if err != nil {
				log.Printf("  ⚠ Ошибка вычисления хеша: %v. Пропускаем.", err)
				os.Remove(tempPath)
				skippedCount++
				return
			}

			// Получаем хеш существующего документа
			existingHash := existingDoc.Hash
			if existingHash == "" && existingDoc.LocalPath != "" {
				if computedHash, err := hashFile(existingDoc.LocalPath); err == nil {
					existingHash = computedHash
				}
			}

			if existingHash != "" && newHash == existingHash {
				log.Printf("  ○ Хеш совпадает с существующим документом. Пропускаем дубликат: %s", baseID)
				os.Remove(tempPath)
				skippedCount++
				return
			}

			log.Printf("  ! Хеш отличается - это другой документ. Используем id: %s", sourceID)
			localPath = filepath.Join(p.DocsDir, sourceID+".pdf")

			// Перемещаем временный файл в итоговый
			if err := os.Rename(tempPath, localPath); err != nil {
				log.Printf("  ✗ Ошибка перемещения файла: %v", err)
				os.Remove(tempPath)
				return
			}
			hash = newHash
		} else {
			// Документа с таким baseID ещё нет - используем baseID как sourceID
			sourceID = baseID
			// Регистрируем ID в usedSourceIDs
			p.usedSourceIDs[sourceID] = 1

			if pdfURL == "" {
				log.Printf("  ⊘ PDF не найден на странице")
				return
			}

			filename := sourceID + ".pdf"
			localPath = filepath.Join(p.DocsDir, filename)

			log.Printf(" Обработка: %s (id: %s)", shortTitle, sourceID)

			if _, err := os.Stat(localPath); err != nil {
				log.Printf("  ↓ Скачивание: %s", filename)
				if err := p.downloadFileWithRetry(pdfURL, localPath); err != nil {
					log.Printf("  ✗ Ошибка скачивания: %v", err)
					return
				}
			} else {
				log.Printf("  ○ Файл уже существует локально")
			}

			var err error
			hash, err = hashFile(localPath)
			if err != nil {
				log.Printf("  ⚠ Ошибка вычисления хеша: %v", err)
				hash = ""
			}
		}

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

	log.Printf("\nИтого: добавлено %d, пропущено %d, отсеяно как не нужное %d", savedCount, skippedCount, junkCount)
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

// pruneJunk удаляет из metadata.json и с диска документы, которые уже успели
// скачаться и не прошли фильтр. dryRun=true только показывает список.
// Удаляем только файлы внутри legal_docs, чтобы не задеть чужие данные
// из-за ошибочного пути в реестре.
// Запуск: ./fstec-parser -prune=apply (собранный бинарник).
func (p *Parser) pruneJunk(dryRun bool) error {
	if err := p.LoadMetadata(); err != nil {
		return err
	}

	docsRoot, err := filepath.Abs(p.DocsDir)
	if err != nil {
		return err
	}

	kept := make([]Document, 0, len(p.Metadata.Documents))
	removed := 0

	for _, doc := range p.Metadata.Documents {
		reason := junkReason(doc.ShortName+" "+doc.SourceName, doc.DocType)
		if reason == "" {
			kept = append(kept, doc)
			continue
		}

		removed++

		if dryRun {
			log.Printf("⊘ [dry-run] %s - %s", doc.SourceID, reason)
			kept = append(kept, doc)
			continue
		}

		if doc.LocalPath != "" {
			absPath, absErr := filepath.Abs(doc.LocalPath)
			// Проверяем, что файл действительно внутри legal_docs:
			// HasPrefix пропустил бы соседний каталог legal_docs_backup.
			inside := false
			if absErr == nil {
				if rel, relErr := filepath.Rel(docsRoot, absPath); relErr == nil {
					inside = rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator))
				}
			}
			if inside {
				if rmErr := os.Remove(absPath); rmErr != nil && !os.IsNotExist(rmErr) {
					log.Printf("  ⚠ Не удалось удалить файл %s: %v", absPath, rmErr)
				}
			} else {
				log.Printf("  ⚠ Файл вне legal_docs, не трогаем: %s", doc.LocalPath)
			}
		}

		log.Printf("⊘ Удалено: %s - %s", doc.SourceID, reason)
	}

	if dryRun {
		log.Printf("\nК удалению: %d из %d. Запусти с -prune=apply, чтобы удалить по-настоящему.", removed, len(p.Metadata.Documents))
		return nil
	}

	p.Metadata.Documents = kept
	if err := p.SaveMetadata(); err != nil {
		return err
	}

	log.Printf("\nУдалено: %d, осталось: %d", removed, len(kept))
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

	// Флаг для разовой чистки: dry - посмотреть список, apply - удалить
	pruneMode := flag.String("prune", "", "чистка уже скачанного: dry - показать, apply - удалить")
	flag.Parse()

	if err := os.MkdirAll(docsDir, 0755); err != nil {
		log.Fatalf("Ошибка создания директории: %v", err)
	}

	parser := NewParser(docsDir, metadataFile)

	if *pruneMode != "" {
		log.Printf("=== Режим очистки (%s) ===", *pruneMode)
		if err := parser.pruneJunk(*pruneMode != "apply"); err != nil {
			log.Fatalf("Ошибка очистки: %v", err)
		}
		return
	}

	log.Println("=== Начало обработки документов ФСТЭК ===")
	if err := parser.ProcessAllDocuments(); err != nil {
		log.Fatalf("Ошибка обработки: %v", err)
	}

	//if err := parser.RunPythonScript("ingest.py"); err != nil {
	//	log.Printf("Предупреждение: %v", err)
	//}

	log.Println("=== Готово! ===")
}
