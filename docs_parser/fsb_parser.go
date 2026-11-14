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

type FSBParser struct {
	BaseURL      string
	DocsDir      string
	MetadataFile string
	OutdatedFile string
	Metadata     *Metadata
	Outdated     *Outdated
	Client       *http.Client
}

func NewFSBParser(baseURL, docsDir, metadataFile string) *FSBParser {
	tr := &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true},
	}
	client := &http.Client{
		Transport: tr,
		Timeout:   60 * time.Second,
	}
	return &FSBParser{
		BaseURL:      baseURL,
		DocsDir:      docsDir,
		MetadataFile: metadataFile,
		OutdatedFile: "outdated.json",
		Metadata:     &Metadata{Documents: []Document{}},
		Outdated:     &Outdated{Outdated: []OutdatedDoc{}},
		Client:       client,
	}
}

func (p *FSBParser) LoadMetadata() error {
	if _, err := os.Stat(p.MetadataFile); os.IsNotExist(err) {
		return nil
	}
	data, err := os.ReadFile(p.MetadataFile)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, p.Metadata)
}

func (p *FSBParser) SaveMetadata() error {
	data, err := json.MarshalIndent(p.Metadata, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(p.MetadataFile, data, 0644)
}

func (p *FSBParser) LoadOutdated() error {
	if _, err := os.Stat(p.OutdatedFile); os.IsNotExist(err) {
		return nil
	}
	data, err := os.ReadFile(p.OutdatedFile)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, p.Outdated)
}

func (p *FSBParser) doGet(url string) (*http.Response, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
	req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
	req.Header.Set("Accept-Language", "ru-RU,ru;q=0.9")
	return p.Client.Do(req)
}

// isJunkText определяет, является ли строка мусорной для файла info
func isJunkText(text string) bool {
	t := strings.ToLower(text)

	// Блоки настроек шрифта и размера
	junkPatterns := []string{
		"интервал между буквами",
		"свернуть настройки",
		"размер шрифта",
		"доп. настройки",
		"обычная версия сайта",
		"шрифт:",
		"arial",
		"times new roman",
		"цвет:",
		"телефон доверия",
		"электронный адрес",
		"почтовый адрес",
		"большая лубянка",
		"© центр по лицензированию",
		"при использовании материалов ссылка",
		"1999 - 2026",
	}

	for _, pattern := range junkPatterns {
		if strings.Contains(t, pattern) {
			return true
		}
	}

	// Элементы навигационного меню
	menuItems := []string{
		"общие сведения",
		"лицензирование",
		"аккредитация",
		"сертификация",
		"ввоз/вывоз",
		"нотификация",
		"карта сайта",
	}

	if len(text) < 50 {
		for _, item := range menuItems {
			if t == item {
				return true
			}
		}
	}

	return false
}

func (p *FSBParser) scrapeFSBInfo() error {
	pages := []string{
		"common.htm",
		"license.htm",
		"accred.htm",
		"certification.htm",
		"in-out.htm",
		"notif.htm",
	}

	var allMarkdown strings.Builder
	allMarkdown.WriteString("# Сводная информация с сайта Центра по лицензированию, сертификации и защите государственной тайны ФСБ России\n\n")
	allMarkdown.WriteString(fmt.Sprintf("*Дата индексации: %s*\n\n", time.Now().Format("02.01.2006")))
	allMarkdown.WriteString("---\n\n")

	for _, page := range pages {
		pageURL := p.BaseURL + page
		resp, err := p.doGet(pageURL)
		if err != nil {
			continue
		}

		doc, err := goquery.NewDocumentFromReader(resp.Body)
		resp.Body.Close()
		if err != nil {
			continue
		}

		var pageText strings.Builder
		doc.Find("h1, h2, h3, h4, p, li").Each(func(i int, s *goquery.Selection) {
			if s.Parent().Is("nav") || s.Parent().Is("footer") || s.Parent().Is("header") {
				return
			}
			text := strings.TrimSpace(s.Text())
			if text == "" {
				return
			}

			if isJunkText(text) {
				return
			}

			nodeName := s.Get(0).Data
			switch nodeName {
				case "h1":
					pageText.WriteString("# " + text + "\n\n")
				case "h2":
					pageText.WriteString("## " + text + "\n\n")
				case "h3":
					pageText.WriteString("### " + text + "\n\n")
				case "h4":
					pageText.WriteString("#### " + text + "\n\n")
				case "li":
					pageText.WriteString("- " + text + "\n")
				case "p":
					pageText.WriteString(text + "\n\n")
			}
		})

		if strings.TrimSpace(pageText.String()) != "" {
			allMarkdown.WriteString(fmt.Sprintf("## Раздел: %s\n\n", strings.TrimSuffix(page, ".htm")))
			allMarkdown.WriteString(pageText.String())
			allMarkdown.WriteString("\n---\n\n")
		}
	}

	if allMarkdown.Len() > 0 {
		todayStr := time.Now().Format("2006-01-02")
		filename := fmt.Sprintf("fsb-info-%s.md", todayStr)
		filePath := filepath.Join(p.DocsDir, filename)

		if _, err := os.Stat(filePath); os.IsNotExist(err) {
			if err := os.WriteFile(filePath, []byte(allMarkdown.String()), 0644); err != nil {
				return fmt.Errorf("ошибка сохранения fsb-info: %v", err)
			}
			log.Printf("✓ Сохранен сводный текстовый файл: %s", filename)
		} else {
			log.Printf("○ Сводный текстовый файл за сегодня уже существует: %s", filename)
		}

		// Добавление в метаданные
		hash, _ := hashFile(filePath)
		sourceID := fmt.Sprintf("fsb-info-%s", strings.ReplaceAll(todayStr, "-", "_"))

		// Проверяем, нет ли уже в метаданных
		alreadyExists := false
		for _, doc := range p.Metadata.Documents {
			if doc.SourceID == sourceID {
				alreadyExists = true
				break
			}
		}

		if !alreadyExists {
			docEntry := Document{
				SourceID:    sourceID,
				SourceName:  "Сводная информация с сайта Центра по лицензированию, сертификации и защите государственной тайны ФСБ России",
				ShortName:   "Сводная информация ЦЛСЗ ФСБ России",
				Issuer:      "ФСБ России",
				IssuerCode:  "fsb",
				DocType:     "Сводный информационный документ",
				DocDate:     todayStr,
				Status:      "действующий",
				Categories:  []string{"общее", "ТЗИ", "шифрование", "лицензирование"},
				URL:         p.BaseURL,
				LocalPath:   filePath,
				Hash:        hash,
				Downloaded:  true,
				LastChecked: time.Now(),
			}
			p.Metadata.Documents = append(p.Metadata.Documents, docEntry)
			if err := p.SaveMetadata(); err != nil {
				log.Printf("  ⚠ Ошибка сохранения метаданных для fsb-info: %v", err)
			} else {
				log.Printf("✓ Добавлены метаданные для: %s", sourceID)
			}
		} else {
			log.Printf("○ Запись уже есть в метаданных: %s", sourceID)
		}
	}
	return nil
}

// Документы с правового сайта, которых нет (или не всегда есть) на сайтах
// ФСТЭК, ФСБ и Росстандарта. Первые три - лицензионные положения по линии ФСБ,
// остальные закрывают дырки в базе: персональные данные, подпись, КИИ, тайна.
// Так как эти документы ни там, ни там не представлены - скачиваем в последнем
// по очереди парсере. Тем более тут уже есть загрузка со сторонних сайтов
var targetDocuments = []struct {
	url  string
	name string
}{
	{
		url: "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-16042012-n-313/",
		name: `Постановление Правительства РФ от 16.04.2012 N 313 (ред. от 28.08.2026) "Об утверждении Положения о лицензировании деятельности по разработке, производству, распространению шифровальных (криптографических) средств, информационных систем и телекоммуникационных систем, защищенных с использованием шифровальных (криптографических) средств, выполнению работ, оказанию услуг в области шифрования информации, техническому обслуживанию шифровальных (криптографических) средств, информационных систем и телекоммуникационных систем, защищенных с использованием шифровальных (криптографических) средств (за исключением случая, если техническое обслуживание шифровальных (криптографических) средств, информационных систем и телекоммуникационных систем, защищенных с использованием шифровальных (криптографических) средств, осуществляется для обеспечения собственных нужд юридического лица или индивидуального предпринимателя)"`,
	},
	{
		url: "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-12042012-n-287/",
		name: `Постановление Правительства РФ от 12.04.2012 N 287 (ред. от 03.02.2023) "Об утверждении Положения о лицензировании деятельности по разработке, производству, реализации и приобретению в целях продажи специальных технических средств, предназначенных для негласного получения информации"`,
	},
	{
		url: "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-16042012-n-314/",
		name: `Постановление Правительства РФ от 16.04.2012 N 314 (ред. от 03.02.2023) "Об утверждении Положения о лицензировании деятельности по выявлению электронных устройств, предназначенных для негласного получения информации (за исключением случая, если указанная деятельность осуществляется для обеспечения собственных нужд юридического лица или индивидуального предпринимателя)"`,
	},
	{
		url: "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-01112012-n-1119/",
		name: `Постановление Правительства РФ от 01.11.2012 N 1119 "Об утверждении требований к защите персональных данных при их обработке в информационных системах персональных данных"`,
	},
	{
		url: "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-21032012-n-211/",
		name: `Постановление Правительства РФ от 21.03.2012 N 211 (ред. от 15.04.2019) "Об утверждении перечня мер, направленных на обеспечение выполнения обязанностей, предусмотренных Федеральным законом "О персональных данных" и принятыми в соответствии с ним нормативными правовыми актами, операторами, являющимися государственными или муниципальными органами"`,
	},
	{
		url: "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-15092008-n-687/",
		name: `Постановление Правительства РФ от 15.09.2008 N 687 (ред. от 18.01.2025) "Об утверждении Положения об особенностях обработки персональных данных, осуществляемой без использования средств автоматизации"`,
	},
	{
		url: "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-08062019-n-743-ob-utverzhdenii/",
		name: `Постановление Правительства РФ от 08.06.2019 N 743 "Об утверждении Правил подготовки и использования ресурсов единой сети электросвязи Российской Федерации для обеспечения функционирования значимых объектов критической информационной инфраструктуры"`,
	},
	{
		url: "https://legalacts.ru/doc/FZ-ob-jelektronnoj-podpisi/",
		name: `Федеральный закон от 06.04.2011 N 63-ФЗ (ред. от 31.07.2025) "Об электронной подписи"`,
	},
	{
		url: "https://legalacts.ru/doc/federalnyi-zakon-ot-29072004-n-98-fz-o/",
		name: `Федеральный закон от 29.07.2004 N 98-ФЗ (ред. от 08.08.2024) "О коммерческой тайне"`,
	},
	{
		url: "https://legalacts.ru/doc/ukaz-prezidenta-rf-ot-01052022-n-250-o-dopolnitelnykh/",
		name: `Указ Президента РФ от 01.05.2022 N 250 (ред. от 13.06.2024) "О дополнительных мерах по обеспечению информационной безопасности Российской Федерации"`,
	},
	{
		url: "https://legalacts.ru/doc/ukaz-prezidenta-rf-ot-30032022-n-166-o-merakh/",
		name: `Указ Президента РФ от 30.03.2022 N 166 (ред. от 07.04.2025) "О мерах по обеспечению технологической независимости и безопасности критической информационной инфраструктуры Российской Федерации"`,
	},
	{
		url: "https://legalacts.ru/doc/prikaz-fsb-rf-ot-09022005-n-66/",
		name: `Приказ ФСБ России от 09.02.2005 N 66 (ред. от 12.04.2010) "Об утверждении Положения о разработке, производстве, реализации и эксплуатации шифровальных (криптографических) средств защиты информации (Положение ПКЗ-2005)"`,
	},
	{
		url: "https://legalacts.ru/doc/prikaz-fsb-rossii-ot-19062019-n-282-ob-utverzhdenii/",
		name: `Приказ ФСБ России от 19.06.2019 N 282 (ред. от 07.07.2022) "Об утверждении Порядка информирования ФСБ России о компьютерных инцидентах, реагирования на них, принятия мер по ликвидации последствий компьютерных атак, проведенных в отношении значимых объектов критической информационной инфраструктуры Российской Федерации"`,
	},
	{
		url: "https://legalacts.ru/doc/prikaz-fsb-rossii-ot-24102022-n-524-ob-utverzhdenii/",
		name: `Приказ ФСБ России от 24.10.2022 N 524 "Об утверждении Требований о защите информации, содержащейся в государственных информационных системах, с использованием шифровальных (криптографических) средств"`,
	},
}

func (p *FSBParser) processTargetDocuments() error {
	savedCount, skippedCount := 0, 0

	for _, target := range targetDocuments {
		fullName := cleanText(target.name)
		docDateStr := ExtractDocDate(fullName)
		sourceID := GenerateSourceID(fullName, docDateStr)
		filename := sourceID + ".md"
		localPath := filepath.Join(p.DocsDir, filename)

		fileExists := false
		if _, err := os.Stat(localPath); err == nil {
			fileExists = true
		}

		inMetadata := false
		for _, existing := range p.Metadata.Documents {
			if existing.SourceID == sourceID {
				inMetadata = true
				break
			}
		}

		if fileExists && inMetadata {
			log.Printf("○ Уже существует и в метаданных: %s", sourceID)
			skippedCount++
			continue
		}

		if fileExists && !inMetadata {
			log.Printf("→ Файл существует на диске, но нет в метаданных. Добавляем запись: %s", sourceID)
			hash, _ := hashFile(localPath)
			p.addDocumentToMetadata(target, fullName, docDateStr, sourceID, localPath, hash)
			savedCount++
			continue
		}

		if !fileExists {
			log.Printf("→ Загрузка нового документа: %s", sourceID)
			mdContent, err := p.extractDocumentMarkdown(target.url)
			if err != nil {
				log.Printf("  ✗ Ошибка извлечения текста: %v", err)
				continue
			}
			if strings.TrimSpace(mdContent) == "" {
				log.Printf("  ⚠ Не удалось извлечь текст со страницы")
				continue
			}

			if err := os.WriteFile(localPath, []byte(mdContent), 0644); err != nil {
				log.Printf("  ✗ Ошибка сохранения файла: %v", err)
				continue
			}

			hash, _ := hashFile(localPath)
			p.addDocumentToMetadata(target, fullName, docDateStr, sourceID, localPath, hash)
			savedCount++
			time.Sleep(300 * time.Millisecond)
		}
	}

	log.Printf("\nИтого по целевым документам: добавлено/обновлено %d, пропущено %d", savedCount, skippedCount)
	return nil
}

func (p *FSBParser) addDocumentToMetadata(target struct{ url, name string }, fullName, docDateStr, sourceID, localPath, hash string) {
	// Проверяем, нет ли уже такого SourceID
	for _, existing := range p.Metadata.Documents {
		if existing.SourceID == sourceID {
			log.Printf("  ○ Запись уже есть в метаданных: %s", sourceID)
			return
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
		SourceID:     sourceID,
		SourceName:   target.name,
		ShortName:    target.name,
		Issuer:       issuer,
		IssuerCode:   issuerCode,
		DocType:      ExtractDocType(fullName),
		DocNumber:    ExtractDocNumber(fullName),
		DocDate:      docDateStr,
		IsOutdated:   isOutdated,
		SupersededBy: supersededBy,
		Status:       status,
		Categories:   ExtractCategories(fullName),
		URL:          target.url,
		LocalPath:    localPath,
		Hash:         hash,
		Downloaded:   true,
		LastChecked:  time.Now(),
	}

	p.Metadata.Documents = append(p.Metadata.Documents, docEntry)
	if err := p.SaveMetadata(); err != nil {
		log.Printf("  ⚠ Ошибка сохранения метаданных: %v", err)
	} else {
		log.Printf("  ✓ Успешно добавлено в метаданные: %s (Категории: %v)", sourceID, docEntry.Categories)
	}
}

func (p *FSBParser) extractDocumentMarkdown(url string) (string, error) {
	resp, err := p.doGet(url)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return "", err
	}

	var md strings.Builder
	title := strings.TrimSpace(doc.Find("h1").First().Text())
	if title != "" {
		md.WriteString("# " + title + "\n\n")
	}

	content := doc.Find(".document-content, .doc-body, body").First()
	content.Find("script, style, nav, footer, header, .sidebar, .menu, .copyright").Remove()

	content.Find("h1, h2, h3, h4, h5, h6, p, li").Each(func(i int, s *goquery.Selection) {
		if s.Parent().Is("p, li, h1, h2, h3, h4, h5, h6") {
			return
		}
		text := strings.TrimSpace(s.Text())
		if text == "" {
			return
		}
		nodeName := s.Get(0).Data
		switch nodeName {
			case "h1":
				if i == 0 {
					return
				}
				md.WriteString("# " + text + "\n\n")
			case "h2":
				md.WriteString("## " + text + "\n\n")
			case "h3":
				md.WriteString("### " + text + "\n\n")
			case "h4":
				md.WriteString("#### " + text + "\n\n")
			case "li":
				md.WriteString("- " + text + "\n")
			case "p":
				md.WriteString(text + "\n\n")
		}
	})

	return md.String(), nil
}

func cleanText(s string) string {
	s = strings.ReplaceAll(s, "", "")
	s = strings.ReplaceAll(s, "\x00", "")
	re := regexp.MustCompile(`[<>:"/\\|?*\x00-\x1F]`)
	s = re.ReplaceAllString(s, " ")
	s = strings.Join(strings.Fields(s), " ")
	return strings.TrimSpace(s)
}

func GenerateSourceID(title string, docDate string) string {
	s := cleanText(title)
	s = strings.ToLower(s)
	issuer := "fsb"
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
	}

	docNumber := ""
	patterns := []string{
		`(?i)N\s+([\d\-A-Za-z/]+)`,
		`(?i)№\s*([\d\-A-Za-z/]+)`,
		`(?i)(\d+-фз)`,
	}
	for _, pattern := range patterns {
		re := regexp.MustCompile(pattern)
		matches := re.FindStringSubmatch(s)
		if len(matches) > 1 {
			docNumber = strings.ReplaceAll(matches[1], "/", "-")
			break
		}
	}

	if docNumber != "" {
		// Номер может прийти с хвостовым дефисом: «63-ФЗ» режется по «ф»,
		// поэтому подчищаем края и заодно убираем суффикс «ФЗ» у законов
		docNumber = strings.Trim(docNumber, "-")
		if docType == "fz" {
			docNumber = strings.TrimSuffix(strings.ToLower(docNumber), "фз")
			docNumber = strings.Trim(docNumber, "-")
		}
		return fmt.Sprintf("%s-%s-%s", issuer, docType, docNumber)
	} else if docDate != "" {
		dateClean := strings.ReplaceAll(docDate, "-", "_")
		return fmt.Sprintf("%s-%s-%s", issuer, docType, dateClean)
	}
	h := sha256.Sum256([]byte(title))
	return fmt.Sprintf("%s-%s-%s", issuer, docType, hex.EncodeToString(h[:])[:8])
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
	return "ФСБ России", "fsb"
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
	return "Документ"
}

func ExtractDocNumber(title string) string {
	s := strings.ToLower(title)
	reFz := regexp.MustCompile(`(?i)(\d+)\s*-?\s*фз`)
	if matches := reFz.FindStringSubmatch(s); len(matches) > 1 {
		return matches[1]
	}
	patterns := []string{
		`(?i)N\s+([\d\-]+)`,
		`(?i)№\s*([\d\-]+)`,
	}
	for _, pattern := range patterns {
		re := regexp.MustCompile(pattern)
		matches := re.FindStringSubmatch(s)
		if len(matches) > 1 {
			return strings.TrimRight(matches[1], "-")
		}
	}
	return ""
}

func ExtractDocDate(title string) string {
	// У названий с правового сайта дата обычно цифрами: «от 01.11.2012»
	reNum := regexp.MustCompile(`от\s+(\d{1,2})\.(\d{1,2})\.(\d{4})`)
	if m := reNum.FindStringSubmatch(title); len(m) == 4 {
		return fmt.Sprintf("%s-%02s-%02s", m[3], m[2], m[1])
	}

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
		{[]string{"критической информационной инфраструктуры"}, "КИИ"},
		{[]string{"компьютерных инцидентах", "компьютерных атак", "госсопка"}, "инциденты"},
		{[]string{"государственной тайне", "государственную тайну", "государственная тайна"}, "государственная тайна"},
		{[]string{"коммерческой тайне", "коммерческую тайну", "коммерческая тайна"}, "коммерческая тайна"},
		{[]string{"электронной подписи", "электронная подпись"}, "электронная подпись"},
		{[]string{"лицензировани"}, "лицензирование"},
		{[]string{"сертификаци"}, "сертификация"},
		{[]string{"экспортного контроля"}, "экспортный контроль"},
		{[]string{"межсетевых экран", "антивирусн", "средств защиты информации"}, "СЗИ"},
		{[]string{"государственных информационных систем"}, "ГИС"},
		{[]string{"информационных систем"}, "ИС"},
		{[]string{"технической защит", "защите информации"}, "ТЗИ"},
		{[]string{"угроз безопасности"}, "угрозы"},
		{[]string{"уязвимост"}, "уязвимости"},
		{[]string{"аттестац"}, "аттестация"},
		{[]string{"шифровальн", "криптографическ"}, "шифрование"},
		{[]string{"специальных технических средств", "негласного получения"}, "СТС"},
	}
	for _, item := range categoryMap {
		for _, keyword := range item.keywords {
			if strings.Contains(s, keyword) {
				categories = append(categories, item.category)
				break
			}
		}
	}
	if len(categories) == 0 {
		categories = append(categories, "общее")
	}
	return categories
}

func (p *FSBParser) checkSuperseded(sourceID string) *string {
	for _, od := range p.Outdated.Outdated {
		if od.SourceID == sourceID && od.SupersededBy != "" {
			return &od.SupersededBy
		}
	}
	return nil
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

func main() {
	currentDir, err := os.Getwd()
	if err != nil {
		log.Fatalf("Не удалось определить текущую директорию: %v", err)
	}

	rootDir := filepath.Join(currentDir, "..")
	docsDir := filepath.Join(rootDir, "legal_docs")
	metadataFile := filepath.Join(currentDir, "metadata.json")

	if err := os.MkdirAll(docsDir, 0755); err != nil {
		log.Fatalf("Ошибка создания директории: %v", err)
	}

	parser := NewFSBParser("http://clsz.fsb.ru/clsz/", docsDir, metadataFile)

	// Загружаем существующие метаданные
	if err := parser.LoadMetadata(); err != nil {
		log.Printf("Не удалось загрузить метаданные: %v", err)
	}
	if err := parser.LoadOutdated(); err != nil {
		log.Printf("Не удалось загрузить outdated.json: %v", err)
	}

	log.Println("=== Начало обработки данных ФСБ ===")

	// Сводку страниц сайта ФСБ (scrapeFSBInfo) не собираем.
	// По сути это не нормативный документ, однако как подсказка
	// будет другой документ с сведениями обо всех нормативных документах,
	// а не только тех, что указаны в ФСБ
	//
	// if err := parser.scrapeFSBInfo(); err != nil {
	// 	log.Printf("Предупреждение при сборе информации ФСБ: %v", err)
	// }

	if err := parser.processTargetDocuments(); err != nil {
		log.Fatalf("Ошибка обработки целевых документов: %v", err)
	}

	log.Println("=== Готово! ===")
}
