import Foundation

/// MiniCPM5 emits standalone <function name="..."><param name="...">...</param></function>.
struct MiniCPM5ToolCallParser: ToolCallParser {
    let startTag: String? = "<function"
    let endTag: String? = "</function>"

    func frameEnd(in text: String) -> String.Index? {
        var cursor = text.startIndex
        while let tag = text.range(of: "<", range: cursor..<text.endIndex) {
            let suffix = text[tag.lowerBound...]
            if suffix.hasPrefix("<![CDATA[") {
                guard let close = text.range(of: "]]>", range: tag.upperBound..<text.endIndex)
                else { return nil }
                cursor = close.upperBound
            } else if suffix.hasPrefix("</function>") {
                return text.index(tag.lowerBound, offsetBy: "</function>".count)
            } else {
                cursor = tag.upperBound
            }
        }
        return nil
    }

    func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        let delegate = FunctionXML()
        let parser = XMLParser(data: Data(content.utf8))
        parser.shouldResolveExternalEntities = false
        parser.delegate = delegate
        guard parser.parse(), !delegate.invalid, let name = delegate.name else { return nil }
        let schemas = getParameterConfig(funcName: name, tools: tools)
        let arguments = delegate.arguments.mapValues { $0 as any Sendable }
        var normalized = arguments
        for (key, value) in delegate.arguments {
            normalized[key] =
                ToolArgumentNormalization.normalize(
                    .string(value), schema: schemas[key] as? [String: any Sendable]
                ).sendableValue
        }
        return ToolCall(function: .init(name: name, arguments: normalized))
    }

    private final class FunctionXML: NSObject, XMLParserDelegate {
        var name: String?
        var arguments: [String: String] = [:]
        var parameter: String?
        var text = ""
        var depth = 0
        var invalid = false

        func parser(
            _ parser: XMLParser, didStartElement elementName: String,
            namespaceURI: String?, qualifiedName qName: String?, attributes: [String: String]
        ) {
            depth += 1
            guard let name = attributes["name"], !name.isEmpty, attributes.count == 1 else {
                invalid = true
                parser.abortParsing()
                return
            }
            if depth == 1 && elementName == "function" {
                self.name = name
            } else if depth == 2 && elementName == "param" && arguments[name] == nil {
                parameter = name
                text = ""
            } else {
                invalid = true
                parser.abortParsing()
            }
        }
        func parser(_ parser: XMLParser, foundCharacters string: String) {
            if parameter != nil {
                text += string
            } else if !string.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                invalid = true
                parser.abortParsing()
            }
        }
        func parser(_ parser: XMLParser, foundCDATA CDATABlock: Data) {
            guard parameter != nil, let value = String(data: CDATABlock, encoding: .utf8) else {
                invalid = true
                parser.abortParsing()
                return
            }
            text += value
        }
        func parser(
            _ parser: XMLParser, didEndElement elementName: String,
            namespaceURI: String?, qualifiedName qName: String?
        ) {
            if elementName == "param", let parameter {
                arguments[parameter] = text
                self.parameter = nil
            }
            depth -= 1
        }
    }
}
