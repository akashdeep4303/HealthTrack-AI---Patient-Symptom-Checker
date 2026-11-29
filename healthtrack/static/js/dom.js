function h(tag, props) {
  const node = document.createElement(tag);
  const children = Array.prototype.slice.call(arguments, 2);
  props = props || {};
  Object.keys(props).forEach(function (key) {
    const value = props[key];
    if (value == null || value === false) return;
    if (key === "className") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "hidden") node.hidden = Boolean(value);
    else if (key.indexOf("on") === 0 && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else node.setAttribute(key, value === true ? "" : value);
  });
  children.forEach(function (child) {
    if (child == null || child === false) return;
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  });
  return node;
}
